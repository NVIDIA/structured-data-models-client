# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linked clocks preserve source facts and require one parent per hop."""

import warnings
from contextlib import contextmanager

import pandas as pd
import pytest
from customer_journeys import (
    ANCHOR,
    SOURCES,
    PartialPartnerSource,
    frame,
    materialized,
    purchases,
)
from generated_sources import InMemorySource, arrow, opened

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client._rust.errors import render
from sdm_client.errors import StructuredDataError

QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'
#: The date of each sale, on the `Dates` row its `OrderDateKey` names,
#: directly or through a `DateReferences` row.
LINKED = {
    1: 'Sales.OrderDateKey -> Dates.DateKey -> Dates.Date',
    2: 'Sales.OrderDateKey -> DateReferences.ReferenceKey -> '
    'DateReferences.DateKey -> Dates.DateKey -> Dates.Date',
}


def query(hops: int = 1) -> str:
    """`QUERY` counting each sale by its linked date."""
    return QUERY.replace(', 0, 30, days)', f', 0, 30, days ON {LINKED[hops]})')


def linked_data(hops=1):
    data = purchases()
    data.pop('CustomerDetails')
    sales = data['Sales'].dropna(subset=['CustomerKey']).copy()
    dates = pd.date_range(ANCHOR - pd.Timedelta(days=120), periods=240)
    data['Dates'] = pd.DataFrame({'DateKey': range(240), 'Date': dates})
    sales['OrderDateKey'] = (sales.pop('PurchasedAt') - dates[0]).dt.days
    data['Sales'] = sales
    keys = {
        'Customers': 'CustomerKey',
        'Products': 'ProductKey',
        'Sales': 'SaleKey',
        'Dates': 'DateKey',
    }
    links = [
        Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
        Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
    ]
    if hops == 2:
        data['DateReferences'] = pd.DataFrame(
            {'ReferenceKey': range(240), 'DateKey': range(240)}
        )
        keys['DateReferences'] = 'ReferenceKey'
        links += [
            Relationship(
                'Sales', 'OrderDateKey', 'DateReferences', 'ReferenceKey'
            ),
            Relationship('DateReferences', 'DateKey', 'Dates', 'DateKey'),
        ]
    else:
        links += [Relationship('Sales', 'OrderDateKey', 'Dates', 'DateKey')]
    return data, dict(
        primary_keys=keys,
        relationships=links,
        time_columns={'Sales': None, 'Dates': 'Date'},
    )


@contextmanager
def described(source, data, options, scratch):
    options = dict(options)
    if source == 'frames':
        options.pop('check_keys', None)
    if source == 'partial':
        yield Schema.from_source(
            PartialPartnerSource({n: arrow(t) for n, t in data.items()}),
            **options,
        )
        return
    with opened(source, data, scratch) as db:
        yield (
            Schema.from_data(data, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


@pytest.mark.parametrize(
    'source,check_keys',
    [(source, False) for source in SOURCES] + [('duckdb', True)],
)
@pytest.mark.parametrize(
    'parent,hops', [('Dates', 1), ('DateReferences', 2), ('Dates', 2)]
)
def test_each_linked_time_parent_must_be_unique(
    source, parent, hops, check_keys, tmp_path
):
    data, options = linked_data(hops)
    # Below the ordinary one-percent repeated-key tolerance.
    duplicate = data[parent].iloc[[130]].copy()
    duplicate.iloc[0, 1] = data[parent].iloc[131, 1]
    data[parent] = pd.concat([data[parent], duplicate], ignore_index=True)
    with pytest.raises(StructuredDataError) as caught:
        with described(
            source, data, {**options, 'check_keys': check_keys}, tmp_path
        ) as schema:
            PredictiveQuery(query(hops), schema).labels(24, anchor_time=ANCHOR)
    message = str(caught.value)
    assert 'OrderDateKey' in message and parent in message
    assert 'unique' in message.lower() and '1' in message


def test_linked_parent_is_checked_again_after_source_mutation(tmp_path):
    data, options = linked_data(2)
    source = InMemorySource(
        {name: arrow(table) for name, table in data.items()}
    )
    schema = Schema.from_source(source, **options)
    data['Dates'] = pd.concat(
        [data['Dates'], data['Dates'].iloc[[130]]], ignore_index=True
    )
    source.tables['Dates'] = arrow(data['Dates'])
    with pytest.raises(StructuredDataError, match='unique'):
        PredictiveQuery(query(2), schema).labels(24, anchor_time=ANCHOR)


@pytest.mark.parametrize('source', SOURCES)
def test_a_query_inferred_clock_also_requires_unsanitized_unique_parents(
    source, tmp_path
):
    """A date read through a link whose parent key repeats is refused,
    naming the link's path as a query writes it.

    Assumptions:
    - One order is held twice, a day apart.
    """
    from test_window_on import ITEMS, KEYS, LINKS, on, world

    data = world()
    duplicate = data['orders'].iloc[[0]].copy()
    duplicate['order_date'] += pd.Timedelta(days=1)
    data['orders'] = pd.concat([data['orders'], duplicate], ignore_index=True)
    options = dict(
        primary_keys=KEYS,
        relationships=LINKS,
        time_columns={'orders': 'order_date', 'reviews': 'review_date'},
    )
    with pytest.raises(
        StructuredDataError, match='unique parent key'
    ) as refused:
        with described(source, data, options, tmp_path) as schema:
            PredictiveQuery(on(ITEMS, 'orders.order_date'), schema).labels(
                24, anchor_time=pd.Timestamp('2024-06-01')
            )
    assert (
        "Linked time 'order_items.order_id -> orders.order_id -> "
        "orders.order_date' requires unique parent key 'orders.order_id'"
    ) in str(refused.value)


def test_inferred_clock_validation_respects_available_memory(monkeypatch):
    from test_window_on import ITEMS, KEYS, LINKS, on, world

    from sdm_client._rust import facts

    schema = Schema.from_data(
        world(),
        primary_keys=KEYS,
        relationships=LINKS,
        time_columns={'orders': 'order_date', 'reviews': 'review_date'},
    )
    monkeypatch.setattr(
        facts, 'memory', lambda: {'available': 1, 'read_from': 'meminfo'}
    )
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(on(ITEMS, 'orders.order_date'), schema).labels(
            24, anchor_time=pd.Timestamp('2024-06-01')
        )
    assert caught.value.details['rule'] == 'linked_time_validation_limit'
    assert caught.value.details['limit'] == 'max_bytes'


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('hops', [1, 2])
@pytest.mark.parametrize(
    'missing', ['null_link', 'unmatched_link', 'null_date']
)
def test_missing_resolved_dates_count_source_facts(
    source, hops, missing, tmp_path
):
    """Sales whose linked date is missing are counted, once, in one report
    naming the linked date by its written path.

    Assumptions:
    - A date goes missing by a null link, a link to no row, or an empty
      `Dates.Date`; a number naming no date stops the run instead
      (`test_a_linked_date_naming_no_date_stops_the_run`).
    """
    data, options = linked_data(hops)
    sales = data['Sales']
    if missing in ('null_link', 'unmatched_link'):
        sales['OrderDateKey'] = sales.OrderDateKey.astype('Int64')
        sales.loc[[0, 1, 2], 'OrderDateKey'] = (
            pd.NA if missing == 'null_link' else 99999
        )
        missing_count = 3
    else:
        key = int(sales.OrderDateKey.iloc[0])
        missing_count = int((sales.OrderDateKey == key).sum())
        data['Dates'].loc[key, 'Date'] = pd.NaT
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with described(source, data, options, tmp_path) as schema:
            PredictiveQuery(query(hops), schema).labels(24, anchor_time=ANCHOR)
    reports = [
        str(w.message) for w in caught if 'source row(s)' in str(w.message)
    ]
    assert len(reports) == 1, [str(w.message) for w in caught]
    assert f'{missing_count} of {len(sales)} source row(s)' in reports[0]
    # The report names the linked date by its written path.
    assert LINKED[hops] in reports[0]
    assert 'TIME_VALUES_UNREAD' in reports[0] and '__kumo_' not in reports[0]


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('hops', [1, 2])
def test_a_linked_date_naming_no_date_stops_the_run(source, hops, tmp_path):
    """A linked date held as a `YYYYMMDD` number that names no date stops
    the run, naming the number.

    Assumptions:
    - `Dates.Date` holds `YYYYMMDD` numbers; the row of the first sale's
      date holds 20240230.
    - The core names the first reading that meets the number. Frames, and
      the sources that derive a linked date themselves (declaring
      `derived_times`: DuckDB and Postgres), meet it reading
      `Dates.Date`, the dates' own time column. On the sources whose
      linked date the core derives (SQLite, custom, partner, partial), it
      is met reading the linked date, and the path is named.
    """
    data, options = linked_data(hops)
    key = int(data['Sales'].OrderDateKey.iloc[0])
    dates = data['Dates']
    dates['Date'] = dates.Date.dt.strftime('%Y%m%d').astype('int64')
    dates.loc[key, 'Date'] = 20240230

    with pytest.raises(StructuredDataError) as caught:
        with described(source, data, options, tmp_path) as schema:
            PredictiveQuery(query(hops), schema).labels(24, anchor_time=ANCHOR)

    named = (
        'Dates.Date'
        if source in ('frames', 'duckdb', 'postgres')
        else LINKED[hops]
    )
    assert caught.value.code == 'INVALID_REQUEST'
    assert caught.value.message == render(
        'time_number_no_date',
        {'column': named, 'example': '20240230', 'format': 'YYYYMMDD'},
    )


@pytest.mark.parametrize('source', SOURCES)
def test_invalid_linked_text_names_the_fact_time_path(source, tmp_path):
    data, options = linked_data()
    data['Dates']['Date'] = data['Dates'].Date.astype(str)
    data['Dates'].loc[31, 'Date'] = 'not-a-date'
    with pytest.raises(StructuredDataError) as caught:
        with described(source, data, options, tmp_path) as schema:
            PredictiveQuery(query(), schema).labels(24, anchor_time=ANCHOR)
    assert caught.value.code == 'INVALID_REQUEST'
    # Frames read the declared date itself; sources read it through the link.
    named = 'Dates.Date' if source == 'frames' else LINKED[1]
    assert f'{named} contains values that do not read as a date' in str(
        caught.value
    )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('missing', [None, 99999])
def test_a_missing_intermediate_link_counts_all_referencing_facts(
    source, missing, tmp_path
):
    data, options = linked_data(2)
    references = data['DateReferences']
    references['DateKey'] = references.DateKey.astype('Int64')
    references.loc[31, 'DateKey'] = missing
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with described(source, data, options, tmp_path) as schema:
            PredictiveQuery(query(2), schema).labels(24, anchor_time=ANCHOR)
    reports = [
        str(w.message) for w in caught if 'source row(s)' in str(w.message)
    ]
    assert len(reports) == 1
    assert '24 of 576 source row(s)' in reports[0]
    assert LINKED[2] in reports[0]


def canonical(request):
    """Preserve every payload value/multiplicity, ignoring only row order and clock spelling."""

    def normalize(value):
        if isinstance(value, str) and value.startswith('__kumo_time_'):
            return 'PurchasedAt'
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            out = {
                normalize(key): normalize(item) for key, item in value.items()
            }
            if 'columns' in out and 'rows' in out:
                columns = sorted(out['columns'])
                positions = [out['columns'].index(column) for column in columns]
                out['rows'] = sorted(
                    ([row[i] for i in positions] for row in out['rows']),
                    key=repr,
                )
                out['columns'] = columns
            return out
        return value

    return [
        normalize(
            {
                key: payload[key]
                for key in ('task', 'schema', 'context', 'predict')
            }
        )
        for payload in request.payloads
    ]


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('hops', [1, 2])
@pytest.mark.parametrize('precision', ['us', 'ns'])
@pytest.mark.parametrize('clock', ['current', 'before_epoch', 'offset'])
def test_linked_clock_window_endpoints_are_exact(
    source, hops, precision, clock, tmp_path
):
    if precision == 'ns' and (
        source in ('sqlite', 'postgres')
        or (source == 'duckdb' and clock == 'offset')
    ):
        pytest.skip(
            'This SQL transport stores timestamp values at microsecond precision'
        )
    data, options = linked_data(hops)
    anchor = pd.Timestamp('1969-03-01') if clock == 'before_epoch' else ANCHOR
    if clock == 'offset':
        anchor = anchor.tz_localize('UTC').tz_convert('America/Los_Angeles')
    unit = pd.Timedelta(1, unit=precision)
    upper = anchor + pd.Timedelta(days=30)
    data['Dates']['Date'] = data['Dates'].Date.astype('datetime64[ns]')
    if clock == 'offset':
        data['Dates']['Date'] = (
            data['Dates']
            .Date.dt.tz_localize('UTC')
            .dt.tz_convert('America/Los_Angeles')
        )
    data['Dates'].loc[50:55, 'Date'] = [
        anchor - unit,
        anchor,
        anchor + unit,
        upper - unit,
        upper,
        upper + unit,
    ]
    data['Sales'] = pd.DataFrame(
        {
            'SaleKey': range(6),
            'CustomerKey': [0] * 6,
            'ProductKey': [101] * 6,
            'OrderDateKey': range(50, 56),
            'Amount': [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        }
    )
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(query(hops), schema).labels(
            24, anchor_time=anchor
        )
    assert labels.loc[labels.ENTITY == 0, 'TARGET'].tolist() == [28.0]


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('hops', [1, 2])
@pytest.mark.parametrize('clock', ['timestamp', 'text', 'zoned'])
def test_linked_clock_matches_inline_labels_and_model_inputs(
    source, hops, clock, tmp_path
):
    """Counting each sale by its linked date gives the labels and model
    inputs that the same date, copied onto the sale, gives.

    Assumptions:
    - A date named with `ON` must be a declared time column of its table,
      so both sides declare `Dates.Date`: a date stored as text is read as
      a date, and sent, on both sides.
    """
    data, options = linked_data(hops)
    if clock == 'zoned':
        data['Dates']['Date'] = (
            data['Dates']
            .Date.dt.tz_localize('UTC')
            .dt.tz_convert('America/Los_Angeles')
        )
    if clock == 'text':
        data['Dates']['Date'] = data['Dates'].Date.astype(str)
    inline = {name: table.copy() for name, table in data.items()}
    inline['Sales']['PurchasedAt'] = inline['Sales'].OrderDateKey.map(
        inline['Dates'].set_index('DateKey').Date
    )
    own_options = {
        **options,
        'time_columns': {'Sales': 'PurchasedAt', 'Dates': 'Date'},
    }
    with described(source, inline, own_options, tmp_path) as schema:
        own = materialized(QUERY, schema, [0, 1])
    with described(source, data, options, tmp_path) as schema:
        linked = materialized(query(hops), schema, [0, 1])
    assert canonical(linked) == canonical(own)
    for payload in canonical(linked):
        for part in ('context', 'predict'):
            instances = frame(payload[part]['instance_table']).set_index(
                'instance_id'
            )
            sales = frame(payload[part]['related_tables']['Sales'])
            assert not sales.duplicated(
                payload['schema']['related_tables']['Sales']['primary_key']
            ).any()
            for row in sales.itertuples():
                assert pd.Timestamp(row.PurchasedAt) <= pd.Timestamp(
                    instances.loc[row.instance_id, '__kumo_anchor_time']
                )
            if part == 'context':
                # Each independent 30-day window contains 2+3+3+5 units per customer.
                assert all(
                    instances.TARGET
                    == (instances['__kumo_entity_ref_0'] + 1) * 13
                )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('precision', ['us', 'ns'])
def test_a_fact_just_after_the_anchor_never_reaches_the_model(
    source, precision, tmp_path
):
    if precision == 'ns' and source in ('sqlite', 'postgres'):
        pytest.skip(
            'This SQL transport stores timestamp values at microsecond precision'
        )
    data, options = linked_data(2)
    predict_at = ANCHOR + pd.Timedelta(days=60)
    data['Sales']['SourceDateMarker'] = data['Sales'].OrderDateKey.astype(float)
    data['Dates']['Date'] = data['Dates'].Date.astype('datetime64[ns]')
    data['Dates'].loc[181, 'Date'] = predict_at + pd.Timedelta(
        1, unit=precision
    )
    with described(source, data, options, tmp_path) as schema:
        request = materialized(query(2), schema, [0, 1])
    for payload in request.payloads:
        rows = frame(payload['predict']['related_tables']['Sales'])
        # Keys are remapped and wire timestamps are microseconds; retain a source feature.
        assert 180.0 in set(rows.SourceDateMarker)
        assert 181.0 not in set(rows.SourceDateMarker)


@pytest.mark.parametrize(
    'source,clock',
    [
        ('frames', 'current'),
        ('duckdb', 'current'),
        ('custom', 'current'),
        ('partner', 'current'),
        ('partial', 'current'),
        ('partial', 'before_epoch'),
        ('partial', 'zoned'),
    ],
)
def test_neighbor_caps_keep_the_latest_nanosecond_for_inline_and_linked_clocks(
    source, clock, tmp_path
):
    data, options = linked_data(2)
    context_at = (
        pd.Timestamp('1969-03-01') if clock == 'before_epoch' else ANCHOR
    )
    predict_at = context_at + pd.Timedelta(days=60)
    data['Sales']['SourceDateMarker'] = data['Sales'].OrderDateKey.astype(float)
    dates = data['Dates']
    dates['Date'] = dates.Date.astype('datetime64[ns]') + (context_at - ANCHOR)
    dates.loc[180, 'Date'] = predict_at - pd.Timedelta(nanoseconds=200)
    dates.loc[181, 'Date'] = predict_at - pd.Timedelta(nanoseconds=100)
    if clock == 'zoned':
        dates['Date'] = dates.Date.dt.tz_localize('UTC').dt.tz_convert(
            'America/Los_Angeles'
        )
    schedule = {
        int(key): pd.Timestamp(dates.loc[key, 'Date']).value
        for key in data['Sales'].OrderDateKey.unique()
    }
    requests = []
    for linked in (False, True):
        tables = {name: table.copy() for name, table in data.items()}
        times = options['time_columns']
        if not linked:
            tables['Sales']['PurchasedAt'] = tables['Sales'].OrderDateKey.map(
                dates.set_index('DateKey').Date
            )
            times = {'Sales': 'PurchasedAt'}
        with described(
            source, tables, {**options, 'time_columns': times}, tmp_path
        ) as schema:
            request = PredictiveQuery(
                query(2) if linked else QUERY, schema
            ).materialize(
                model=KumoRelational(),
                indices=[0, 1],
                anchor_time=predict_at,
                context_anchor_time=context_at,
                num_context_samples=48,
                num_neighbors=[1],
            )
        requests.append(request)
        for payload in request.payloads:
            for part in ('context', 'predict'):
                instances = frame(payload[part]['instance_table']).set_index(
                    'instance_id'
                )
                rows = frame(payload[part]['related_tables']['Sales'])
                assert len(rows) == len(instances)
                assert rows.instance_id.is_unique
                for row in rows.itertuples():
                    anchor = pd.Timestamp(
                        instances.loc[row.instance_id, '__kumo_anchor_time']
                    ).value
                    latest = max(
                        (at, key)
                        for key, at in schedule.items()
                        if at <= anchor
                    )[1]
                    assert row.SourceDateMarker == latest
            assert set(
                frame(
                    payload['predict']['related_tables']['Sales']
                ).SourceDateMarker
            ) == {181.0}
    assert canonical(requests[0]) == canonical(requests[1])
