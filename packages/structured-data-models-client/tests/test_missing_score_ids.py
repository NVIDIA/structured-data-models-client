# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lookup failures and whole-table preparation facts on public requests."""

import warnings
from datetime import date
from decimal import Decimal

import pandas as pd
import pytest
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, SanitizationReport
from sdm_client.errors import StructuredDataError

QUERY = 'PREDICT Customers.Spend FOR EACH Customers.CustomerKey'


def customers():
    return pd.DataFrame(
        {
            'CustomerKey': list(range(1, 21)),
            'Spend': [float(i) for i in range(20)],
            'CreatedAt': pd.date_range('2024-01-01', periods=20),
        }
    )


def score(query, ids):
    return query.materialize(
        model=KumoRelational(),
        indices=ids,
        rows_per_call=1,
        anchor_time=pd.Timestamp('2024-02-01'),
        num_context_samples=8,
    )


@pytest.mark.parametrize(
    'source', ['frames', 'duckdb', 'sqlite', 'postgres', 'custom', 'partial']
)
def test_missing_ids_across_batches_and_valid_order(source, tmp_path):
    data = {'Customers': customers()}
    options = dict(primary_keys={'Customers': 'CustomerKey'}, relationships=[])
    with described(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        for ids in ([3, 73, 1, 29], [73, 29]):
            with pytest.raises(StructuredDataError) as caught:
                score(query, ids)
            error = caught.value
            assert error.code == 'INVALID_REQUEST'
            assert error.details['keys'] == [73, 29]
            assert error.details['table'] == 'Customers'
            assert 'remove' in str(error).lower()
        valid = score(query, [3, 1])
        assert [
            p['predict']['instance_table']['rows'][0][1] for p in valid.payloads
        ] == [3, 1]


def test_sanitized_scoring_ids_distinguish_absent_from_unusable_time(tmp_path):
    data = customers()
    data.loc[data.CustomerKey.isin([2, 4]), 'CreatedAt'] = pd.NaT
    options = dict(
        primary_keys={'Customers': 'CustomerKey'},
        time_columns={'Customers': 'CreatedAt'},
        relationships=[],
    )
    with described('frames', {'Customers': data}, options, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        with pytest.raises(StructuredDataError) as caught:
            score(query, [1, 4, 73, 2])
        error = caught.value
        assert error.code == 'INVALID_REQUEST'
        assert error.details['keys'] == [4, 73, 2]
        assert error.details['missing_time_keys'] == [4, 2]
        assert 'Customers' in str(error) and 'time' in str(error).lower()
        assert 'remove' in str(error).lower()
        assert (
            score(query, [1]).sanitization_report.tables[0].null_time_rows == 2
        )


@pytest.mark.parametrize('source', ['frames', 'partial'])
@pytest.mark.parametrize('kind', ['date', 'tuple', 'decimal', 'string'])
def test_missing_scoring_ids_keep_the_original_identity(source, kind, tmp_path):
    data = customers()
    field = 'CustomerKey'
    if kind == 'date':
        data[field] = data.CreatedAt.dt.date
        missing = date(2030, 3, 2)
        parts = ['2030-03-02']
    elif kind == 'tuple':
        data['Store'] = [f'S-{i}' for i in range(20)]
        field = ('Store', 'CustomerKey')
        missing = ('other-store', 9007199254740993)
        parts = list(map(str, missing))
    elif kind == 'decimal':
        data[field] = [Decimal(i) / 100 for i in range(20)]
        missing = Decimal('0.93')
        parts = ['0.93']
    else:
        data[field] = [f'store-{i}' for i in range(20)]
        missing = 'Unmatched-007'
        parts = [missing]
    entity = field if isinstance(field, str) else '(' + ', '.join(field) + ')'
    options = dict(primary_keys={'Customers': field}, relationships=[])
    with described(source, {'Customers': data}, options, tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT Customers.Spend FOR EACH Customers.' + entity, schema
        )
        with pytest.raises(StructuredDataError) as caught:
            score(query, [missing])
        error = caught.value
        assert error.code == 'INVALID_REQUEST'
        assert 'Customers' in str(error) and all(p in str(error) for p in parts)
        assert 'remove' in str(error).lower()
        if kind == 'tuple':
            assert error.details['keys'] == [
                '("other-store", 9007199254740993)'
            ]
        elif kind == 'decimal':
            assert error.details['keys'] == [missing]
        else:
            assert error.details['keys'] == [str(missing)]


@pytest.mark.parametrize('source', ['duckdb', 'partial'])
def test_sampled_sources_name_tables_without_whole_table_counts(
    source, tmp_path
):
    data = {'Customers': customers(), 'Other': pd.DataFrame({'id': range(3)})}
    options = dict(
        primary_keys={'Customers': 'CustomerKey', 'Other': 'id'},
        relationships=[],
    )
    with described(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        db = schema.source
        for ids in ([3, 1], [3, 2]):
            before = db.asked.count('scan') if source == 'partial' else 0
            request = score(query, ids)
            reads = list(db.asked) if source == 'partial' else []
            report = request.sanitization_report
            assert report.status == 'unavailable' and report.tables == ()
            assert set(report.unavailable_tables) == set(data)
            if source == 'partial':
                # The existing draw and two bounded lookups use eight fallback
                # scans. Reporting adds no per-table scan on either call.
                assert reads.count('scan') - before == 8
                assert db.asked == reads


def test_unavailable_table_names_are_immutable_and_legacy_construction_still_works():
    assert SanitizationReport('unavailable', ()).unavailable_tables == ()
    names = ['Customers']
    report = SanitizationReport('unavailable', (), names)
    names.clear()
    assert report.unavailable_tables == ('Customers',)
    import pickle

    assert pickle.loads(pickle.dumps(report)) == report
    legacy = SanitizationReport('unavailable')
    object.__delattr__(legacy, 'unavailable_tables')
    assert pickle.loads(pickle.dumps(legacy)).unavailable_tables == ()
    with pytest.raises(ValueError):
        SanitizationReport('not_applicable', (), ('Customers',))


def test_explicit_null_scoring_id_names_table_and_correction(tmp_path):
    with described(
        'frames',
        {'Customers': customers()},
        dict(primary_keys={'Customers': 'CustomerKey'}),
        tmp_path,
    ) as schema:
        with pytest.raises(StructuredDataError) as caught:
            score(PredictiveQuery(QUERY, schema), [1, None, 2])
        assert caught.value.code == 'INVALID_REQUEST'
        assert caught.value.details['table'] == 'Customers'
        assert caught.value.details['positions'] == [1]
        assert 'remove' in str(caught.value).lower()


@pytest.mark.parametrize('missing_count', [12, 20])
def test_frame_counts_when_most_or_all_dates_are_unusable(missing_count):
    from sdm_client import Schema

    data = customers()
    schema = Schema.from_data(
        {'Customers': data},
        primary_keys={'Customers': 'CustomerKey'},
        time_columns={'Customers': 'CreatedAt'},
        relationships=[],
    )
    schema['Customers'].data.loc[: missing_count - 1, 'CreatedAt'] = pd.NaT
    query = PredictiveQuery(QUERY, schema)
    if missing_count == 20:
        with pytest.raises(StructuredDataError) as caught:
            score(query, [20])
        assert 'Found no valid rows' in str(caught.value)
        assert caught.value.details['input_rows'] == 20
        assert caught.value.details['output_rows'] == 0
        assert caught.value.details['null_time_rows'] == 20
    else:
        report = score(query, [20]).sanitization_report.tables[0]
        assert (
            report.input_rows,
            report.output_rows,
            report.null_time_rows,
        ) == (20, 8, 12)


@pytest.mark.parametrize(
    'day, unread', [(None, 0), ('9999-01-01', 1)], ids=['none', 'far']
)
@pytest.mark.parametrize('source', ['duckdb', 'sqlite', 'custom', 'partial'])
def test_a_source_refuses_customers_with_no_usable_date_as_frames_do(
    source, day, unread, tmp_path
):
    """Customers none of whom has a usable date are refused on a source as
    on frames: no valid row in their table, in the same words and with the
    same counts. Dates too far to hold are said once to be left out.

    Assumptions:
    - `CreatedAt` is the customers' time column. Each of the 20 rows holds
      no date, or 9999-01-01, past the years 1677 to 2262 the engine holds.
    - Counted by hand: 20 rows read, none kept, 20 with no usable time.
    """
    data = customers()
    data['CreatedAt'] = pd.Series([day] * 20, dtype='datetime64[us]')
    options = dict(
        primary_keys={'Customers': 'CustomerKey'},
        time_columns={'Customers': 'CreatedAt'},
        relationships=[],
    )
    refused = {}
    for route in ('frames', source):
        with described(route, {'Customers': data}, options, tmp_path) as schema:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                with pytest.raises(StructuredDataError) as raised:
                    score(PredictiveQuery(QUERY, schema), [20])
        details = raised.value.details
        refused[route] = (
            str(raised.value),
            [
                details[k]
                for k in ('input_rows', 'output_rows', 'null_time_rows')
            ],
            [
                str(w.message)
                for w in caught
                if str(w.message).startswith('[TIME_VALUES_UNREAD]')
            ],
        )

    words, counts, said = refused[source]
    assert refused[source] == refused['frames']
    assert words.startswith(
        "[INVALID_REQUEST] Found no valid rows in table 'Customers'"
    ), words
    assert counts == [20, 0, 20]
    assert len(said) == unread, said
    assert all('Customers.CreatedAt' in t and '20 row(s)' in t for t in said)


@pytest.mark.parametrize('source', ['duckdb', 'partial'])
def test_static_source_lookup_can_retain_rows_with_null_dates(source, tmp_path):
    data = customers()
    data.loc[data.CustomerKey == 3, 'CreatedAt'] = pd.NaT
    options = dict(
        primary_keys={'Customers': 'CustomerKey'},
        time_columns={'Customers': 'CreatedAt'},
        relationships=[],
    )
    with described(source, {'Customers': data}, options, tmp_path) as schema:
        request = score(PredictiveQuery(QUERY, schema), [3])
        assert (
            request.payloads[0]['predict']['instance_table']['rows'][0][1] == 3
        )
        assert request.sanitization_report.unavailable_tables == ('Customers',)


def test_many_missing_ids_keep_complete_details_and_a_bounded_message(tmp_path):
    with described(
        'frames',
        {'Customers': customers()},
        dict(primary_keys={'Customers': 'CustomerKey'}),
        tmp_path,
    ) as schema:
        missing = [91, 84, 76, 99, 82, 75, 94]
        with pytest.raises(StructuredDataError) as caught:
            score(PredictiveQuery(QUERY, schema), missing)
        assert caught.value.details['keys'] == missing
        assert 'and 2 more' in str(caught.value)
        assert all(str(k) in str(caught.value) for k in missing[:5])
        assert all(str(k) not in str(caught.value) for k in missing[5:])


@pytest.mark.parametrize('field', ['indices', 'context_indices'])
def test_all_null_ids_keep_their_values_and_positions(field, tmp_path):
    with described(
        'frames',
        {'Customers': customers()},
        dict(primary_keys={'Customers': 'CustomerKey'}),
        tmp_path,
    ) as schema:
        options = {'indices': [1], field: [None, None]}
        with pytest.raises(StructuredDataError) as caught:
            PredictiveQuery(QUERY, schema).materialize(
                model=KumoRelational(), **options
            )
        assert caught.value.code == 'INVALID_REQUEST'
        assert caught.value.details['field'] == field
        assert caught.value.details['table'] == 'Customers'
        if field == 'indices':
            assert caught.value.details['positions'] == [0, 1]
        else:
            assert caught.value.details['keys'] == [None, None]


def test_disappearing_sampled_context_is_a_source_error():
    import pyarrow.compute as pc
    from customer_journeys import PartialPartnerSource
    from generated_sources import arrow

    from sdm_client import Schema
    from sdm_client.provider import KeyIn, Scan

    class ChangingSource(PartialPartnerSource):
        def answer(self, request, expected):
            if isinstance(request, Scan) and any(
                isinstance(f, KeyIn) for f in request.filters
            ):
                table = self.tables['Customers']
                self.tables['Customers'] = table.filter(
                    pc.equal(table['CustomerKey'], 1)
                )
            return super().answer(request, expected)

    source = ChangingSource({'Customers': arrow(customers())})
    schema = Schema.from_source(
        source, primary_keys={'Customers': 'CustomerKey'}, relationships=[]
    )
    with pytest.raises(StructuredDataError) as caught:
        score(PredictiveQuery(QUERY, schema), [1])
    assert caught.value.code == 'INVALID_REQUEST'
    assert caught.value.details['table'] == 'Customers'
    assert caught.value.details['reason'] == 'sampled_context_changed'
    assert 'consistent' in str(caught.value).lower()
    assert 'remove' not in str(caught.value).lower()
