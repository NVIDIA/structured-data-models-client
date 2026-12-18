# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column timestamp formats are honored by public schema and query operations."""

import copy
import pickle
from contextlib import contextmanager

import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import opened
from test_derived_time_streaming import PagedClockSource

from sdm_client import (
    Column,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

SOURCES = ['frames', 'partial', 'extra', 'duckdb', 'sqlite', 'postgres']


@contextmanager
def configured(source, frames, tmp_path, **options):
    if source in ('partial', 'extra'):
        backend = PagedClockSource(
            {
                name: pa.Table.from_pandas(frame)
                for name, frame in frames.items()
            },
            extra=source == 'extra',
        )
        yield Schema.from_source(backend, **options)
    else:
        with opened(source, frames, tmp_path) as backend:
            yield (
                Schema.from_data(frames, **options)
                if backend is None
                else Schema.from_source(backend, **options)
            )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    ('value', 'pattern', 'expected'),
    [
        ('03/04/2024', '%d/%m/%Y', '2024-04-03'),
        ('03/04/2024', '%m/%d/%Y', '2024-03-04'),
        (
            '2024-01-15 12:00:00 America/New_York',
            '%Y-%m-%d %H:%M:%S %Q',
            '2024-01-15T17:00:00',
        ),
        (
            '2024-07-15 12:00:00 America/New_York',
            '%Y-%m-%d %H:%M:%S %Q',
            '2024-07-15T16:00:00',
        ),
        (
            '2024-11-03 01:30:00 -0500 America/New_York',
            '%Y-%m-%d %H:%M:%S %z %Q',
            '2024-11-03T06:30:00',
        ),
        (
            '2024-03-05T00:30:17.123456789+0130',
            '%Y-%m-%dT%H:%M:%S.%f%z',
            '2024-03-04T23:00:17.123456789',
        ),
        (-0.125, 's', '1969-12-31T23:59:59.875'),
        (-1.25, 'ms', '1969-12-31T23:59:59.998750'),
        (-1.5, 'us', '1969-12-31T23:59:59.999998500'),
        (1700000000000000001, 'ns', '2023-11-14T22:13:20.000000001'),
    ],
)
def test_configured_entity_clock(source, value, pattern, expected, tmp_path):
    data = pd.DataFrame(
        {'id': range(40), 'clock': [value] * 40, 'target': range(40)}
    )
    with configured(
        source,
        {'events': data},
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'clock'},
        timestamp_formats={'events': {'clock': pattern}},
    ) as schema:
        assert copy.copy(schema)['events']['clock'].timestamp_format == pattern
        if source == 'frames':
            schema = pickle.loads(pickle.dumps(schema))
        labels = PredictiveQuery(
            'PREDICT events.target FOR EACH events.id', schema
        ).labels(8, anchor_time='entity')
    assert len(labels) == 8
    got = pd.to_datetime(labels['ANCHOR_TIMESTAMP'], utc=True)
    assert (got == pd.Timestamp(expected, tz='UTC')).all()
    assert (labels['TARGET'] == labels['ENTITY']).all()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('linked', [False, True])
def test_format_selects_related_rows(source, linked, tmp_path):
    frames = {
        'users': pd.DataFrame({'uid': range(40), 'target': range(40)}),
        'events': pd.DataFrame(
            {
                'eid': range(80),
                'uid': list(range(40)) * 2,
                'date_id': [1] * 40 + [2] * 40,
                'marker': [1] * 40 + [2] * 40,
            }
        ),
    }
    keys = {'users': 'uid', 'events': 'eid'}
    links = [Relationship('events', 'uid', 'users', 'uid')]
    if linked:
        frames['dates'] = pd.DataFrame(
            {'date_id': [1, 2], 'day': ['03/04/2024', '04/03/2024']}
        )
        keys['dates'] = 'date_id'
        links.append(Relationship('events', 'date_id', 'dates', 'date_id'))
        times = {'events': 'date_id.day', 'dates': None}
        owner = 'dates'
    else:
        frames['events']['day'] = ['03/04/2024'] * 40 + ['04/03/2024'] * 40
        times = {'events': 'day'}
        owner = 'events'
    with configured(
        source,
        frames,
        tmp_path,
        primary_keys=keys,
        relationships=links,
        time_columns=times,
        timestamp_formats={owner: {'day': '%d/%m/%Y'}},
    ) as schema:
        query = PredictiveQuery(
            'PREDICT users.target FOR EACH users.uid', schema
        )
        for pattern, expected in [('%d/%m/%Y', {2}), ('%m/%d/%Y', {1})]:
            schema[owner]['day'].timestamp_format = pattern
            result = query.materialize(
                indices=[0, 1],
                anchor_time=pd.Timestamp('2024-03-15'),
                exclude_cols_dict={owner: ['day']},
                num_context_samples=4,
                num_hops=1,
                num_neighbors=[2],
                random_seed=7,
            )
            events = result.payloads[0]['predict']['related_tables']['events']
            rows = pd.DataFrame(events['rows'], columns=events['columns'])
            assert set(rows['marker']) == expected
            assert 'day' not in events['columns']
            assert not any(
                c.startswith('__kumo_time_') for c in events['columns']
            )


@pytest.mark.parametrize('source', ['frames', 'extra', 'duckdb'])
@pytest.mark.parametrize(
    'value,pattern',
    [
        ('31/02/2024', '%d/%m/%Y'),
        ('2024-03-10 02:30:00 America/New_York', '%Y-%m-%d %H:%M:%S %Q'),
        ('2024-11-03 01:30:00 America/New_York', '%Y-%m-%d %H:%M:%S %Q'),
        (
            '2024-07-15 12:00:00 -0500 America/New_York',
            '%Y-%m-%d %H:%M:%S %z %Q',
        ),
    ],
)
def test_timestamp_format_error_names_value_and_column(
    source, value, pattern, tmp_path
):
    data = pd.DataFrame(
        {'id': range(40), 'clock': [value] * 40, 'target': range(40)}
    )
    with configured(
        source,
        {'events': data},
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'clock'},
        timestamp_formats={'events': {'clock': pattern}},
    ) as schema:
        with pytest.raises(StructuredDataError) as caught:
            PredictiveQuery(
                'PREDICT events.target FOR EACH events.id', schema
            ).labels(2, anchor_time='entity')
    assert caught.value.code == 'INVALID_REQUEST'
    assert 'events.clock' in str(caught.value)
    assert value in str(caught.value)


def test_column_timestamp_format_can_be_set_and_cleared():
    column = Column('clock', 'string', 'timestamp', timestamp_format='%d/%m/%Y')
    assert column.timestamp_format == '%d/%m/%Y'
    column.timestamp_format = None
    assert column.timestamp_format is None
    assert Column('clock', 'string', 'timestamp').timestamp_format is None
    Column(
        'epoch', 'float64', 'timestamp', timestamp_format='s'
    ).check_consistent()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('all_open', [False, True])
def test_two_configured_clocks_preserve_null_expiry(source, all_open, tmp_path):
    data = pd.DataFrame(
        {
            'id': range(40),
            'active': ['01/02/2024'] * 40,
            'target': range(40),
            'expires': pd.Series(
                [
                    None if all_open or i % 2 else '03/01/2024'
                    for i in range(40)
                ],
                dtype='string',
            ),
        }
    )
    with configured(
        source,
        {'events': data},
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'active'},
        timestamp_formats={
            'events': {'active': '%d/%m/%Y', 'expires': '%m/%d/%Y'}
        },
    ) as schema:
        schema['events'].end_time_column = 'expires'
        labels = PredictiveQuery(
            'PREDICT events.target FOR EACH events.id', schema
        ).labels(80, anchor_time=pd.Timestamp('2024-03-02'))
    expected = set(range(40)) if all_open else set(range(1, 40, 2))
    assert set(labels['ENTITY']) == expected


@pytest.mark.parametrize(
    ('value', 'pattern'),
    [('03/04/2024', 's'), (1700000000, '%d/%m/%Y'), (1.5, 'ns')],
)
def test_wrong_timestamp_representation_is_reported(value, pattern, tmp_path):
    data = pd.DataFrame(
        {'id': range(40), 'clock': [value] * 40, 'target': range(40)}
    )
    with configured(
        'extra',
        {'events': data},
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'clock'},
        timestamp_formats={'events': {'clock': pattern}},
    ) as schema:
        with pytest.raises(StructuredDataError) as caught:
            PredictiveQuery(
                'PREDICT events.target FOR EACH events.id', schema
            ).labels(2, anchor_time='entity')
        assert 'events.clock' in str(caught.value)
        assert str(value) in str(caught.value)
        assert pattern in str(caught.value)


@pytest.mark.parametrize('source', SOURCES)
def test_epoch_expiry_accepts_an_explicit_unit(source, tmp_path):
    data = pd.DataFrame(
        {
            'id': range(40),
            'active': [-0.5] * 40,
            'target': range(40),
            'expires': [1500.5 if i % 2 else 999.5 for i in range(40)],
        }
    )
    with configured(
        source,
        {'events': data},
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'active'},
        timestamp_formats={'events': {'active': 's', 'expires': 'ms'}},
    ) as schema:
        schema['events'].end_time_column = 'expires'
        labels = PredictiveQuery(
            'PREDICT events.target FOR EACH events.id', schema
        ).labels(80, anchor_time=pd.Timestamp('1970-01-01 00:00:01'))
        assert set(labels['ENTITY']) == set(range(1, 40, 2))


@pytest.mark.parametrize('extra', [False, True])
def test_configured_link_reads_only_demanded_parent_values(extra):
    from sdm_client import provider as p

    source = PagedClockSource(
        {
            'users': pa.table({'uid': range(40), 'target': range(40)}),
            'events': pa.table(
                {
                    'eid': [0, 1],
                    'uid': [0, 1],
                    'date_id': [0, 1],
                    'marker': [10, 11],
                }
            ),
            'dates': pa.table(
                {
                    'date_id': range(2000),
                    'day': ['03/04/2024', '04/03/2024']
                    + ['not requested'] * 1998,
                }
            ),
        },
        extra=extra,
    )
    schema = Schema.from_source(
        source,
        primary_keys={'users': 'uid', 'events': 'eid', 'dates': 'date_id'},
        time_columns={'events': 'date_id.day', 'dates': None},
        timestamp_formats={'dates': {'day': '%m/%d/%Y'}},
        relationships=[
            Relationship('events', 'uid', 'users', 'uid'),
            Relationship('events', 'date_id', 'dates', 'date_id'),
        ],
        check_keys=False,
    )
    source.reads.clear()
    result = PredictiveQuery(
        'PREDICT users.target FOR EACH users.uid', schema
    ).materialize(
        indices=[0, 1],
        anchor_time=pd.Timestamp('2024-03-15'),
        num_context_samples=4,
        num_neighbors=[2],
        random_seed=7,
    )
    events = result.payloads[0]['predict']['related_tables']['events']
    rows = pd.DataFrame(events['rows'], columns=events['columns'])
    assert rows['marker'].tolist() == [10]
    reads = [
        req
        for req in source.reads
        if isinstance(req, p.Scan)
        and req.table.table == 'dates'
        and 'day' in req.columns
    ]
    assert reads
    assert all(
        any(isinstance(f, p.KeyIn) for f in req.filters) for req in reads
    )


@pytest.mark.parametrize('source', SOURCES)
def test_formatted_clock_controls_window_labels(source, tmp_path):
    from customer_journeys import PREDICT_AT, SUM, purchases

    frames = purchases()
    sales = frames['Sales'].copy()
    frames['Sales']['PurchasedAt'] = sales.PurchasedAt.dt.strftime('%d|%m|%Y')
    with configured(
        source,
        frames,
        tmp_path,
        primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
        time_columns={'Sales': 'PurchasedAt'},
        timestamp_formats={'Sales': {'PurchasedAt': '%d|%m|%Y'}},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
    ) as schema:
        labels = PredictiveQuery(SUM + 'Customers.CustomerKey', schema).labels(
            96, anchor_time=PREDICT_AT
        )
    assert len(labels) == 24
    assert labels.TARGET.gt(0).any()
    for row in labels.itertuples():
        anchor = pd.Timestamp(row.ANCHOR_TIMESTAMP).tz_localize(None)
        within = sales[
            (sales.CustomerKey == row.ENTITY)
            & (sales.PurchasedAt > anchor)
            & (sales.PurchasedAt <= anchor + pd.Timedelta(days=30))
        ]
        assert row.TARGET == within.Amount.sum()


def test_rebound_schema_keeps_the_format_and_reads_current_data(tmp_path):
    old = pd.DataFrame(
        {'id': range(40), 'day': ['01-02-2024'] * 40, 'value': range(40)}
    )
    new = old.assign(day='04-05-2024')
    with (
        opened('duckdb', {'events': old}, tmp_path) as first,
        opened('duckdb', {'events': new}, tmp_path) as replacement,
    ):
        before = Schema.from_source(
            first,
            primary_keys={'events': 'id'},
            time_columns={'events': 'day'},
            timestamp_formats={'events': {'day': '%d-%m-%Y'}},
        )
        current = before.with_source(replacement)
        assert current['events']['day'].timestamp_format == '%d-%m-%Y'
        labels = PredictiveQuery(
            'PREDICT events.value FOR EACH events.id', current
        ).labels(8, anchor_time='entity')
        assert len(labels) == 8
        assert (
            pd.to_datetime(labels.ANCHOR_TIMESTAMP)
            == pd.Timestamp('2024-05-04')
        ).all()


@pytest.mark.parametrize('source', ['frames', 'extra', 'duckdb'])
def test_clearing_epoch_format_restores_integer_calendar_default(
    source, tmp_path
):
    frames = {
        'events': pd.DataFrame(
            {'id': range(40), 'day': [20240304] * 40, 'target': range(40)}
        )
    }
    with configured(
        source,
        frames,
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'day'},
        timestamp_formats={'events': {'day': 's'}},
    ) as schema:
        query = PredictiveQuery(
            'PREDICT events.target FOR EACH events.id', schema
        )
        before = query.labels(3, anchor_time='entity')
        assert (
            before.ANCHOR_TIMESTAMP == pd.Timestamp(20240304, unit='s')
        ).all()
        schema['events']['day'].timestamp_format = None
        after = query.labels(3, anchor_time='entity')
        assert (after.ANCHOR_TIMESTAMP == pd.Timestamp('2024-03-04')).all()


@pytest.mark.parametrize('source', SOURCES)
def test_model_receives_only_normalized_public_clock(source, tmp_path):
    frames = {
        'users': pd.DataFrame({'uid': range(40), 'target': range(40)}),
        'events': pd.DataFrame(
            {'eid': range(40), 'uid': range(40), 'day': ['03/04/2024'] * 40}
        ),
    }
    with configured(
        source,
        frames,
        tmp_path,
        primary_keys={'users': 'uid', 'events': 'eid'},
        time_columns={'events': 'day'},
        timestamp_formats={'events': {'day': '%d/%m/%Y'}},
        relationships=[Relationship('events', 'uid', 'users', 'uid')],
    ) as schema:
        request = PredictiveQuery(
            'PREDICT users.target FOR EACH users.uid', schema
        ).materialize(
            indices=[0, 1],
            anchor_time=pd.Timestamp('2024-05-01'),
            num_context_samples=4,
            num_neighbors=[2],
        )
        events = request.payloads[0]['predict']['related_tables']['events']
        assert not any(c.startswith('__kumo_time_') for c in events['columns'])
        rows = pd.DataFrame(events['rows'], columns=events['columns'])
        assert len(rows) == 2
        assert (
            pd.to_datetime(rows['day'], utc=True)
            == pd.Timestamp('2024-04-03', tz='UTC')
        ).all()


@pytest.mark.parametrize('source', ['frames', 'extra'])
def test_timestamp_format_mapping_validation(source, tmp_path):
    from types import MappingProxyType

    data = {
        'events': pd.DataFrame({'id': range(40), 'day': ['03/04/2024'] * 40})
    }
    formats = MappingProxyType(
        {'events': MappingProxyType({'day': '%m/%d/%Y'})}
    )
    with configured(
        source, data, tmp_path, timestamp_formats=formats
    ) as schema:
        assert schema['events']['day'].timestamp_format == '%m/%d/%Y'
    with pytest.raises(StructuredDataError) as caught:
        with configured(
            source, data, tmp_path, timestamp_formats={'events': {'day': 123}}
        ):
            pass
    assert caught.value.code == 'INVALID_REQUEST'
    assert 'events.day' in str(caught.value)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('kind', ['row', 'aggregate'])
def test_formatted_clock_predicate_type_matches_read(source, kind, tmp_path):
    from customer_journeys import ANCHOR, purchases

    tables = purchases()
    tables['Sales']['PurchasedAt'] = (
        tables['Sales'].PurchasedAt - pd.Timestamp('1970-01-01')
    ) // pd.Timedelta(seconds=1)
    query = (
        'PREDICT COUNT(Sales.* WHERE Sales.PurchasedAt > {}, 0, 30, days) FOR EACH Customers.CustomerKey'
        if kind == 'row'
        else 'PREDICT COUNT(Sales.*, 0, 30, days) FOR EACH Customers.CustomerKey WHERE MAX(Sales.PurchasedAt, -INF, 0, days) > {}'
    )
    with configured(
        source,
        tables,
        tmp_path,
        primary_keys={
            'Sales': 'SaleKey',
            'Customers': 'CustomerKey',
            'Products': 'ProductKey',
            'CustomerDetails': 'CustomerKey',
        },
        time_columns={'Sales': 'PurchasedAt'},
        timestamp_formats={'Sales': {'PurchasedAt': 's'}},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
    ) as schema:
        labels = PredictiveQuery(query.format('2024-02-01'), schema).labels(
            24, anchor_time=ANCHOR
        )
        assert len(labels) == 24
        assert set(labels.TARGET) == {4.0}
        selected = PredictiveQuery(query.format('2024-03-15'), schema).labels(
            24, anchor_time=ANCHOR
        )
        if kind == 'row':
            assert len(selected) == 24
            assert set(selected.TARGET) == {1.0}
        else:
            assert selected.empty
        with pytest.raises(StructuredDataError) as error:
            PredictiveQuery(query.format('1706745600'), schema).labels(
                24, anchor_time=ANCHOR
            )
        assert error.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('source', SOURCES)
def test_pql_can_filter_the_parent_column_of_a_configured_clock(
    source, tmp_path
):
    from customer_journeys import ANCHOR
    from test_linked_dates import linked_data

    tables, options = linked_data()
    tables['Dates']['Date'] = tables['Dates'].Date.dt.strftime('%d|%m|%Y')
    options['time_columns']['Dates'] = None
    with configured(
        source,
        tables,
        tmp_path,
        **options,
        timestamp_formats={'Dates': {'Date': '%d|%m|%Y'}},
    ) as schema:
        assert schema['Dates'].time_column is None
        query = 'PREDICT COUNT(Sales.* WHERE Dates.Date > {}, 0, 30, days) FOR EACH Customers.CustomerKey'
        for cutoff, count in [('2024-02-01', 4), ('2024-03-15', 1)]:
            labels = PredictiveQuery(query.format(cutoff), schema).labels(
                24, anchor_time=ANCHOR
            )
            assert len(labels) == 24
            assert set(labels.TARGET) == {count}
        with pytest.raises(StructuredDataError) as error:
            PredictiveQuery(query.format('1706745600'), schema).labels(
                24, anchor_time=ANCHOR
            )
        assert error.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('source', ['frames', 'extra', 'duckdb'])
def test_formatted_primary_key_keeps_its_numeric_pql_identity(source, tmp_path):
    data = {
        'events': pd.DataFrame(
            {'id': range(1700000000, 1700000040), 'target': range(40)}
        )
    }
    with configured(
        source,
        data,
        tmp_path,
        primary_keys={'events': 'id'},
        time_columns={'events': 'id'},
        timestamp_formats={'events': {'id': 's'}},
    ) as schema:
        labels = PredictiveQuery(
            'PREDICT events.target FOR EACH events.id WHERE events.id > 1700000030',
            schema,
        ).labels(20, anchor_time='entity')
    assert set(labels.ENTITY) == set(range(1700000031, 1700000040))
    assert (
        pd.to_datetime(labels.ENTITY, unit='s') == labels.ANCHOR_TIMESTAMP
    ).all()


@pytest.mark.parametrize('source', ['frames', 'extra', 'duckdb'])
def test_formatted_composite_key_component_keeps_numeric_identity(
    source, tmp_path
):
    data = pd.DataFrame(
        [
            (store, epoch, store + epoch)
            for store in range(8)
            for epoch in range(4)
        ],
        columns=['store', 'epoch', 'target'],
    )
    with configured(
        source,
        {'events': data},
        tmp_path,
        primary_keys={'events': ['store', 'epoch']},
        time_columns={'events': 'epoch'},
        timestamp_formats={'events': {'epoch': 's'}},
    ) as schema:
        labels = PredictiveQuery(
            'PREDICT events.target FOR EACH events.(store, epoch) WHERE events.epoch > 1',
            schema,
        ).labels(40, anchor_time='entity')
    assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
        (store, epoch): target
        for store, epoch, target in data.itertuples(index=False, name=None)
        if epoch > 1
    }


@pytest.mark.parametrize('source', ['frames', 'extra', 'duckdb'])
def test_date_entity_and_relationship_round_trip_with_format(source, tmp_path):
    from test_date_keys import world

    data = world('date')
    with configured(
        source,
        data,
        tmp_path,
        primary_keys={
            'accounts': 'account_id',
            'balances': 'snapshot',
            'events': 'event_id',
        },
        time_columns={'balances': 'snapshot', 'events': 'at'},
        relationships=[
            Relationship('balances', 'account_id', 'accounts', 'account_id'),
            Relationship('events', 'snapshot', 'balances', 'snapshot'),
        ],
        timestamp_formats={
            'balances': {'snapshot': '%Y-%m-%d'},
            'events': {'snapshot': '%Y-%m-%d'},
        },
    ) as schema:
        labels = PredictiveQuery(
            'PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot',
            schema,
        ).labels(60)
    events = data['events']
    assert len(labels) == 60
    for entity, anchor, target in labels[
        ['ENTITY', 'ANCHOR_TIMESTAMP', 'TARGET']
    ].itertuples(index=False, name=None):
        when = pd.Timestamp(anchor)
        assert pd.Timestamp(entity).date() in set(data['balances'].snapshot)
        assert (
            target
            == (
                (events.snapshot == pd.Timestamp(entity).date())
                & (events['at'] > when)
                & (events['at'] <= when + pd.Timedelta(days=30))
            ).sum()
        )
