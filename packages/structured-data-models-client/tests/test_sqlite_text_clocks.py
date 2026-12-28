# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored text clocks use the same complete-column reader as source scans."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest
from customer_journeys import (
    PREDICT_AT,
    SUM,
    PartialPartnerSource,
    assert_past_only,
    described,
    purchases,
)
from generated_sources import LimitedSource, arrow, opened
from test_context_time_cut import ANCHOR, QUERY, world

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    RelationalTask,
    Relationship,
    Schema,
    Source,
    StructuredDataError,
)
from sdm_client.provider import Fallback, Neighbors, Scan, TextTimes


class StoredTextSource(PartialPartnerSource):
    """Partial capabilities, shuffled scan batches and filters returning extras."""

    def capabilities(self):
        return replace(
            super().capabilities(),
            compares_stored_times=True,
            text_times=TextTimes.VALUE_BY_VALUE,
        )


@contextmanager
def source_schema(source, tables, tmp_path):
    if source == 'sqlite':
        with described(source, tables, tmp_path) as schema:
            yield schema
    elif source == 'custom-neighbors':
        with opened('sqlite', tables, tmp_path) as sqlite:

            class NativeNeighbors(Source):
                """A caller's Source with native reads and no database policy."""

                asked = []

                def capabilities(self):
                    return replace(
                        sqlite.capabilities(),
                        engine=None,
                        fallback=Fallback(max_rows=10_000_000, max_bytes=2**31),
                    )

                def answer(self, request, expected):
                    self.asked.append(request.name)
                    return sqlite.answer(request, expected)

            with source_schema(NativeNeighbors(), tables, tmp_path) as schema:
                yield schema
    else:
        db = (
            source
            if isinstance(source, Source)
            else StoredTextSource(
                {name: arrow(tables[name]) for name in ['Customers', 'Sales']}
            )
        )
        yield Schema.from_source(
            db,
            primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
            time_columns={'Sales': 'PurchasedAt'},
            relationships=[
                Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
            ],
        )
        assert 'scan' in db.asked


@pytest.mark.parametrize(
    ('source', 'offset'),
    [('duckdb', '-05:00'), ('partial', '-05:00'), ('sqlite', '-0500')],
)
def test_text_offset_is_applied_before_window_selection(
    source, offset, tmp_path
):
    # 20:00 at UTC-5 belongs to the next day. Comparing wall time would
    # put the first hour of the answer window into the model's history.
    tables = purchases()
    sales = tables['Sales']
    instants = sales.PurchasedAt + pd.Timedelta(hours=1)
    sales.loc[instants == PREDICT_AT + pd.Timedelta(hours=1), 'Amount'] += 1000
    sales['PurchasedAt'] = (instants - pd.Timedelta(hours=5)).dt.strftime(
        f'%Y-%m-%d %H:%M:%S{offset}'
    )
    with described(
        source, tables, tmp_path, expect_time_bounds=False
    ) as schema:
        query = PredictiveQuery(SUM + 'Customers.CustomerKey', schema)
        labels = query.labels(96, anchor_time=PREDICT_AT)
        request = query.materialize(
            indices=[0, 1], anchor_time=PREDICT_AT, model=KumoRelational()
        )
        grouped = PredictiveQuery(
            SUM + 'Customers.Preference, Products.Kind', schema
        ).labels(96, anchor_time=PREDICT_AT)
        supplied = schema.materialize_examples(
            RelationalTask('regression', 'Customers'),
            pd.DataFrame(
                {
                    'ENTITY': [0, 1],
                    'TARGET': [3, 4],
                    'ANCHOR_TIMESTAMP': [PREDICT_AT - pd.Timedelta(days=30)]
                    * 2,
                }
            ),
            pd.DataFrame(
                {'ENTITY': [2, 3], 'ANCHOR_TIMESTAMP': [PREDICT_AT] * 2}
            ),
        )
    assert len(labels) == 24
    for row in labels.itertuples():
        selected = sales[
            (sales.CustomerKey == row.ENTITY)
            & (instants > PREDICT_AT)
            & (instants <= PREDICT_AT + pd.Timedelta(days=30))
        ]
        assert row.TARGET == selected.Amount.sum()
    assert sorted(grouped.TARGET) == sorted(
        labels.groupby(labels.ENTITY % 3).TARGET.sum()
    )
    for result in (request, supplied):
        assert_past_only(result)
        columns = result.payloads[0]['predict']['related_tables']['Sales'][
            'columns'
        ]
        assert not any(c.startswith('__kumo_time_') for c in columns)


@pytest.mark.parametrize('grouped', [True, False])
def test_check_source_limits_before_parsing_text_dates(grouped, tmp_path):
    tables = purchases()
    del tables['CustomerDetails']
    sales = tables['Sales']
    clock = 'PurchasedAt' if grouped else 'ShippedAt'
    sales[clock] = sales.PurchasedAt.dt.strftime('%Y-%m-%d')
    sales.loc[4, clock] = 'invalid'
    with opened('duckdb', tables, tmp_path) as db:
        schema = Schema.from_source(
            LimitedSource(db, Fallback(max_rows=32, max_bytes=2**25)),
            primary_keys={
                'Customers': 'CustomerKey',
                'Sales': 'SaleKey',
                'Products': 'ProductKey',
            },
            time_columns={
                'Sales': 'PurchasedAt'
                if grouped
                else ['PurchasedAt', 'ShippedAt']
            },
            relationships=[
                Relationship('Sales', key, name, key)
                for key, name in [
                    ('CustomerKey', 'Customers'),
                    ('ProductKey', 'Products'),
                ]
            ],
        )
        query = (
            SUM + 'Customers.Preference, Products.Kind'
            if grouped
            else 'PREDICT SUM(Sales.Amount, 0, 30, days ON Sales.ShippedAt) FOR EACH Customers.CustomerKey'
        )
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(query, schema).labels(96, anchor_time=PREDICT_AT)
        assert refused.value.details['limit'] == 'max_rows'
        assert refused.value.details['request'] == (
            'scan' if grouped else 'neighbors'
        )


@pytest.mark.parametrize('format', ['%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d'])
@pytest.mark.parametrize('source', ['sqlite', 'partial'])
def test_text_clock_labels_match_the_stored_instants(source, format, tmp_path):
    tables = purchases()
    sales = tables['Sales'].copy()
    tables['Sales']['PurchasedAt'] = sales.PurchasedAt.dt.strftime(format)
    with source_schema(source, tables, tmp_path) as schema:
        labels = PredictiveQuery(SUM + 'Customers.CustomerKey', schema).labels(
            96, anchor_time=PREDICT_AT
        )
    assert len(labels) == 24
    assert labels.TARGET.gt(0).any()
    for row in labels.itertuples():
        anchor = pd.Timestamp(row.ANCHOR_TIMESTAMP).tz_localize(None)
        selected = sales[
            (sales.CustomerKey == row.ENTITY)
            & (sales.PurchasedAt > anchor)
            & (sales.PurchasedAt <= anchor + pd.Timedelta(days=30))
        ]
        assert row.TARGET == selected.Amount.sum(), (row.ENTITY, anchor)


@pytest.mark.parametrize(
    'bad', ['not a date', '2024-02-30', '2024-01-01suffix']
)
@pytest.mark.parametrize('source', ['sqlite', 'partial'])
def test_an_invalid_time_reaches_the_reader(source, bad, tmp_path):
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        '%Y-%m-%d'
    )
    tables['Sales'].loc[200, 'PurchasedAt'] = bad
    with source_schema(source, tables, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as raised:
            PredictiveQuery(SUM + 'Customers.CustomerKey', schema).labels(
                48, anchor_time=PREDICT_AT
            )
    assert raised.value.code == 'UNSUPPORTED_REQUEST'
    assert 'text_time' in str(raised.value)


@pytest.mark.parametrize('format', ['%Y-%m-%d', '%m/%d/%Y'])
@pytest.mark.parametrize('kind', ['forecast', 'ranking'])
def test_a_stored_clock_is_reused_by_every_query_part(kind, format, tmp_path):
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        format
    )
    query = (
        'PREDICT SUM(Sales.Amount, 0, 7, days) FORECAST 2 TIMEFRAMES '
        'FOR EACH Customers.CustomerKey'
        if kind == 'forecast'
        else 'PREDICT LIST_DISTINCT(Sales.ProductKey, 0, 30, days) RANK TOP 2 '
        'FOR EACH Customers.CustomerKey'
    )
    options = {} if kind == 'forecast' else {'candidates': [101, 202]}
    with described('sqlite', tables, tmp_path) as schema:
        request = PredictiveQuery(query, schema).materialize(
            indices=[0, 1], anchor_time=PREDICT_AT, **options
        )
    assert len(request.parts) == 2


@pytest.mark.parametrize('source', ['sqlite', 'partial'])
@pytest.mark.parametrize('exclude', [False, True])
@pytest.mark.parametrize('format', ['%Y-%m-%d', '%m/%d/%Y'])
def test_the_parsed_clock_preserves_model_features(
    source, exclude, format, tmp_path
):
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        format
    )
    options = (
        {'exclude_cols_dict': {'Sales': ['PurchasedAt']}} if exclude else {}
    )
    with source_schema(source, tables, tmp_path) as schema:
        request = PredictiveQuery(
            SUM + 'Customers.CustomerKey', schema
        ).materialize(indices=[0, 1], anchor_time=PREDICT_AT, **options)
    for payload in request.payloads:
        for part in ['context', 'predict']:
            table = payload[part]['related_tables']['Sales']
            assert not any(
                name.startswith('__kumo_time_') for name in table['columns']
            )
            assert ('PurchasedAt' in table['columns']) is not exclude
            if not exclude:
                at = table['columns'].index('PurchasedAt')
                assert all(
                    pd.Timestamp(row[at]).isoformat().startswith(row[at][:19])
                    for row in table['rows']
                )


@pytest.mark.parametrize('source', ['sqlite', 'partial'])
@pytest.mark.parametrize('exclude', [False, True])
def test_future_parents_are_cut_even_when_the_clock_is_excluded(
    source, exclude, tmp_path
):
    tables = world()
    orders = tables['orders']
    orders['order_epoch'] = orders.order_date.map(lambda at: at.timestamp())
    orders['order_date'] = orders.order_date.dt.strftime('%m/%d/%Y')
    context = (
        opened('sqlite', tables, tmp_path)
        if source == 'sqlite'
        else nullcontext(
            StoredTextSource(
                {name: arrow(frame) for name, frame in tables.items()}
            )
        )
    )
    with context as db:
        schema = Schema.from_source(
            db,
            primary_keys={
                'customers': 'customer_id',
                'products': 'product_id',
                'orders': 'order_id',
                'order_items': 'item_id',
            },
            time_columns={'orders': 'order_date'},
        )
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[0, 1],
            model=KumoRelational(),
            anchor_time=ANCHOR,
            num_context_samples=40,
            random_seed=3,
            exclude_cols_dict={'orders': ['order_date']} if exclude else {},
        )
    for half in ('context', 'predict'):
        part = request.payloads[0][half]
        instances = pd.DataFrame(
            part['instance_table']['rows'],
            columns=part['instance_table']['columns'],
        )
        anchors = dict(
            zip(
                instances.instance_id,
                pd.to_datetime(instances.__kumo_anchor_time).map(
                    lambda at: at.timestamp()
                ),
                strict=True,
            )
        )
        related = part['related_tables']['orders']
        parents = pd.DataFrame(related['rows'], columns=related['columns'])
        assert len(parents) > 0
        assert (parents.order_epoch <= parents.instance_id.map(anchors)).all()
        assert ('order_date' in parents.columns) is not exclude
        assert not any(
            name.startswith('__kumo_time_') for name in parents.columns
        )


@pytest.mark.parametrize('composite', [False, True])
@pytest.mark.parametrize('limit', ['rows', 'bytes'])
def test_stored_clock_scan_is_bounded_before_parsing(composite, limit):
    class Limited(StoredTextSource):
        armed = False
        scans = []

        def capabilities(self):
            result = super().capabilities()
            return (
                replace(
                    result,
                    fallback=Fallback(
                        max_rows=32 if limit == 'rows' else 10_000,
                        max_bytes=2**20 if limit == 'rows' else 128,
                    ),
                )
                if self.armed
                else result
            )

        def answer(self, request, expected):
            if (
                self.armed
                and isinstance(request, Scan)
                and request.table.table == 'Sales'
            ):
                self.scans.append(request)
                # An over-returning source must be refused before its invalid
                # text is parsed or its answer concatenated by the clock reader.
                return self.tables['Sales'].select(request.columns)
            return super().answer(request, expected)

    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        '%m/%d/%Y'
    )
    db = Limited({name: arrow(tables[name]) for name in ['Customers', 'Sales']})
    schema = Schema.from_source(
        db,
        primary_keys={
            'Customers': 'CustomerKey',
            'Sales': ('SaleKey', 'ProductKey') if composite else 'SaleKey',
        },
        time_columns={'Sales': 'PurchasedAt'},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
    )
    tables['Sales'].loc[200, 'PurchasedAt'] = 'not a date'
    db.tables['Sales'] = arrow(tables['Sales'])
    db.armed = True
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(SUM + 'Customers.CustomerKey', schema).labels(
            48, anchor_time=PREDICT_AT
        )
    assert raised.value.code == 'UNSUPPORTED_REQUEST'
    assert raised.value.details['rule'] == 'fallback_limit'
    assert 'max_' + limit in str(raised.value)
    assert db.scans
    if limit == 'rows':
        assert all(scan.limit == 33 for scan in db.scans)


@pytest.mark.parametrize('source', ['sqlite', 'partial', 'custom-neighbors'])
@pytest.mark.parametrize('format', ['%Y-%m-%d', '%m/%d/%Y'])
@pytest.mark.parametrize('limit', [0, 3])
def test_parsing_the_clock_keeps_the_sources_neighbor_limit(
    source, format, limit, tmp_path
):
    """Parsing text dates keeps each source's neighbor limit per entity.

    Assumptions:
    - Sales.PurchasedAt is text in ``format``.
    - Some instance has at least 3 sales to read.
    """
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        format
    )
    with source_schema(source, tables, tmp_path) as schema:
        query = PredictiveQuery(SUM + 'Customers.CustomerKey', schema)
        options = {
            'indices': [0, 1],
            'anchor_time': PREDICT_AT,
            'random_seed': 7,
        }
        request = query.materialize(num_neighbors=[limit], **options)
    for half in ('context', 'predict'):
        related = request.payloads[0][half]['related_tables']
        if limit == 0:
            assert 'Sales' not in related
        else:
            table = related['Sales']
            at = table['columns'].index('instance_id')
            counts = Counter(row[at] for row in table['rows'])
            assert counts and max(counts.values()) == limit


@pytest.mark.parametrize('source', ['sqlite', 'partial', 'custom-neighbors'])
@pytest.mark.parametrize('format', ['%Y-%m-%d', '%m/%d/%Y'])
@pytest.mark.parametrize('limit', [-1, -2, -1.0, -100.0, -0.5, -1e100])
def test_a_negative_neighbor_limit_is_refused_on_every_source(
    source, format, limit, tmp_path
):
    """A negative neighbor limit is refused alike on each source and format.

    Assumptions:
    - Sales.PurchasedAt is text in ``format``.
    - ``source`` is SQLite, a partial Source or a caller's native Source.
    - The refusal leaves ``source_schema``, so its check that a read
      scanned is skipped: nothing is read.
    """
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        format
    )
    with pytest.raises(StructuredDataError) as raised:
        with source_schema(source, tables, tmp_path) as schema:
            PredictiveQuery(SUM + 'Customers.CustomerKey', schema).materialize(
                indices=[0, 1], anchor_time=PREDICT_AT, num_neighbors=[limit]
            )
    assert raised.value.code == 'INVALID_REQUEST'
    assert raised.value.details['reason'] == 'negative'
    assert raised.value.details['given'] == str(limit)


class OverReturning(Source):
    """SQLite answers; each Sales neighbor page comes four times, undated."""

    def __init__(self, sqlite, limit):
        self.sqlite = sqlite
        self.limit = limit
        self.asked = []
        self.neighbors = 0

    def capabilities(self):
        return replace(
            self.sqlite.capabilities(),
            fallback=Fallback(
                max_rows=1024 if self.limit == 'rows' else 10_000_000,
                max_bytes=2**25 if self.limit == 'rows' else 150_000,
            ),
        )

    def answer(self, request, expected):
        self.asked.append(request)
        answer = pa.table(self.sqlite.answer(request, expected))
        if isinstance(request, Neighbors) and request.table.table == 'Sales':
            self.neighbors += 1
            # One oversized page must be refused before parsing.
            # Later pages cannot retroactively change a parse error
            # in an earlier page that was within the allowance.
            answer = pa.concat_tables([answer] * 4).combine_chunks()
            at = answer.column_names.index('PurchasedAt')
            answer = answer.set_column(
                at,
                answer.schema.field(at),
                pa.array(['not a date'] * len(answer)),
            )
        return answer


@contextmanager
def over_returning(limit, tmp_path):
    """The summed-sales query over an OverReturning source, described."""
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        '%m/%d/%Y'
    )
    with opened('sqlite', tables, tmp_path) as sqlite:
        db = OverReturning(sqlite, limit)
        schema = Schema.from_source(
            db,
            primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
            time_columns={'Sales': 'PurchasedAt'},
            relationships=[
                Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
            ],
        )
        db.asked.clear()
        yield db, PredictiveQuery(SUM + 'Customers.CustomerKey', schema)


@pytest.mark.parametrize('limit', ['rows', 'bytes'])
def test_unbounded_native_neighbors_are_checked_before_clock_parsing(
    limit, tmp_path
):
    """An oversized neighbor page is refused at the allowance, before parsing.

    Assumptions:
    - num_neighbors=[10_000] is over every customer's sales, so reads are whole.
    - The OverReturning source sends each Sales page four times, undated.
    """
    with over_returning(limit, tmp_path) as (db, query):
        with pytest.raises(StructuredDataError) as raised:
            query.materialize(
                indices=[0, 1], anchor_time=PREDICT_AT, num_neighbors=[10_000]
            )
        assert db.neighbors > 0
        assert raised.value.code == 'UNSUPPORTED_REQUEST'
        assert raised.value.details['rule'] == 'fallback_limit'
        assert raised.value.details['limit'] == 'max_' + limit


def test_a_negative_neighbor_bound_asks_the_source_nothing(tmp_path):
    """num_neighbors=[-1] is refused before the source is asked for anything.

    Assumptions:
    - The OverReturning source, described; its request log is then cleared.
    """
    with over_returning('rows', tmp_path) as (db, query):
        with pytest.raises(StructuredDataError) as raised:
            query.materialize(
                indices=[0, 1], anchor_time=PREDICT_AT, num_neighbors=[-1]
            )
        assert db.asked == []
    assert raised.value.code == 'INVALID_REQUEST'
    assert raised.value.details['reason'] == 'negative'


def test_native_neighbor_text_order_uses_later_pages_of_the_same_fetch(
    tmp_path,
):
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        '%m/%d/%Y'
    )
    with opened('sqlite', tables, tmp_path) as sqlite:

        class PagedNeighbors(Source):
            def __init__(self, paged):
                self.paged = paged
                self.neighbors = 0

            def capabilities(self):
                return replace(
                    sqlite.capabilities(),
                    fallback=Fallback(max_rows=1024, max_bytes=2**25),
                )

            def answer(self, request, expected):
                answer = pa.table(sqlite.answer(request, expected))
                if isinstance(request, Neighbors):
                    self.neighbors += 1
                    if self.paged:
                        # Early ambiguous dates need evidence from later
                        # rows of this same native neighbor answer.
                        return pa.RecordBatchReader.from_batches(
                            answer.schema, answer.to_batches(max_chunksize=1)
                        )
                return answer

        results = []
        for paged in [False, True]:
            source = PagedNeighbors(paged)
            schema = Schema.from_source(
                source,
                primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
                time_columns={'Sales': 'PurchasedAt'},
                relationships=[
                    Relationship(
                        'Sales', 'CustomerKey', 'Customers', 'CustomerKey'
                    )
                ],
            )
            request = PredictiveQuery(
                SUM + 'Customers.CustomerKey', schema
            ).materialize(
                indices=[0, 1],
                anchor_time=PREDICT_AT,
                num_context_samples=1,
                num_neighbors=[2],
                random_seed=7,
            )
            assert source.neighbors > 0
            results.append(request.payloads)
        assert results[0] == results[1]


def test_value_forecast_reads_each_key_once_per_native_fetch(tmp_path):
    """Share history across dates without sharing their cutoffs or top rows."""
    tables = purchases()
    tables['Sales']['PurchasedAt'] = tables['Sales'].PurchasedAt.dt.strftime(
        '%m/%d/%Y'
    )

    def forecast(source):
        with source_schema(source, tables, tmp_path) as schema:
            query = PredictiveQuery(
                'PREDICT SUM(Sales.Amount, 0, 30, days) '
                'FORECAST 3 TIMEFRAMES FOR EACH Sales.ProductKey',
                schema,
            )
            return query.materialize(
                indices=[101, 202],
                anchor_time=PREDICT_AT,
                num_neighbors=[3, 3],
                random_seed=7,
            )

    with opened('sqlite', tables, tmp_path) as sqlite:

        class Recording(Source):
            asked = []
            keys = []
            unwindowed_columns = set()

            def capabilities(self):
                return sqlite.capabilities()

            def answer(self, request, expected):
                self.asked.append(request.name)
                answer = sqlite.answer(request, expected)
                if not isinstance(request, Neighbors):
                    return answer
                seeds = request.seeds.reader.read_all()
                if request.window is None:
                    self.unwindowed_columns.add(tuple(seeds.column_names))
                self.keys.append(seeds['key'].to_pylist())
                table = pa.table(answer)
                return pa.RecordBatchReader.from_batches(
                    table.schema, reversed(table.to_batches(max_chunksize=17))
                )

        source = Recording()
        native = forecast(source)
    scanned = forecast('partial')
    assert_past_only(native)
    assert len(native.payloads) == len(scanned.payloads) == 3
    for actual, expected in zip(native.payloads, scanned.payloads, strict=True):
        for half in ('context', 'predict'):
            assert actual[half] == expected[half]
    assert source.unwindowed_columns == {('key', 'batch')}
    for keys in source.keys:
        assert len(keys) == len(set(keys))
