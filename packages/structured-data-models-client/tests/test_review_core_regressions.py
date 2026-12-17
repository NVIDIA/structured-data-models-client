# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporal route and aggregation regressions on SQL and custom Sources."""

from contextlib import nullcontext

import pandas as pd
import pyarrow as pa
import pytest
from customer_journeys import PartialPartnerSource
from generated_sources import opened
from test_source_optimized import OptimizedSource

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError


@pytest.mark.parametrize(
    'source', ['frames', 'duckdb', 'sqlite', 'custom', 'partner', 'partial']
)
def test_no_compound_link_is_inferred_with_or_without_relationships(
    source, tmp_path
):
    """Building a schema finds no link of two columns by names, given
    `relationships=[]` or none: `lines` holds both columns of the key of
    `offers`, and neither schema links them. Given `[]`, it has no
    relationship at all.

    Assumptions:
    - Frames are built by `from_data`, the others by `from_source`; no
      source declares a foreign key.
    """
    import test_composite_keys as fixture

    data = fixture.frames()
    context = (
        nullcontext(
            PartialPartnerSource(
                {
                    name: pa.Table.from_pandas(frame)
                    for name, frame in data.items()
                }
            )
        )
        if source == 'partial'
        else opened(source, data, tmp_path)
    )
    with context as db:
        construct = Schema.from_data if db is None else Schema.from_source
        input_ = data if db is None else db
        options = {'primary_keys': fixture.KEYS, 'time_columns': fixture.TIMES}
        explicit = construct(input_, relationships=[], **options)
        inferred = construct(input_, **options)
    assert explicit.relationships == []
    assert fixture.COMPOSITE_LINK not in fixture.links_printed(explicit)
    assert fixture.pairs_listed(inferred) == []
    assert fixture.COMPOSITE_LINK not in fixture.links_printed(inferred)


@pytest.mark.parametrize('source', ['duckdb', 'postgres', 'partial'])
@pytest.mark.parametrize('zoned', [False, True])
def test_grouped_sizes_respect_utc_cutoffs_and_keep_unzoned_pushdown(
    source, zoned, tmp_path, monkeypatch
):
    import test_per_value_entities as fixture

    from sdm_client._rust.sql_kit import KitRun

    customers = fixture.customers()
    customers.loc[5, 'joined'] = fixture.ANCHOR + pd.Timedelta(hours=2)
    if zoned:
        customers['joined'] = customers.joined.dt.tz_localize('UTC')
    data = {'customers': customers, 'transactions': fixture.transactions()}
    requests = []
    answer = KitRun._answer_wire

    def record(self, wire, keys):
        requests.append(wire)
        return answer(self, wire, keys)

    monkeypatch.setattr(KitRun, '_answer_wire', record)
    context = (
        nullcontext(
            PartialPartnerSource(
                {
                    name: pa.Table.from_pandas(frame)
                    for name, frame in data.items()
                }
            )
        )
        if source == 'partial'
        else opened(source, data, tmp_path)
    )
    with context as db:
        if source in ('duckdb', 'postgres'):
            db.connection.execute("SET TIME ZONE 'America/Los_Angeles'")
        if source == 'duckdb' and not zoned:
            # Explicit wall-time metadata keeps this pushdown case stable
            # across pandas' default timestamp precision changes.
            db.connection.execute(
                'ALTER TABLE customers ALTER COLUMN joined TYPE TIMESTAMP_NS'
            )
        schema = Schema.from_source(
            db,
            primary_keys=fixture.KEYS,
            time_columns=fixture.TIMES,
            relationships=[fixture.LINK],
        )
        request, _ = fixture.materialize(
            fixture.SUM_PER_CITY + fixture.CITY, schema, fixture.ALL_CITIES
        )
    grouped = any(wire.get('table', {}).get('group') for wire in requests)
    earliest = min(
        pd.to_datetime(fixture.instances(request, part).__kumo_anchor_time)
        .dt.tz_localize(None)
        .min()
        for part in ('context', 'predict')
    )
    times = customers.joined.dt.tz_localize(None) if zoned else customers.joined
    counts = customers[times <= earliest].groupby('city').size()
    name, key = fixture.value_table(request)
    for part in ('context', 'predict'):
        rows = fixture.related(request, part, name)
        assert len(rows)
        for value, count in zip(rows[key], rows.__kumo_rows, strict=True):
            assert count == counts.get(value, 0)
    assert grouped == (source != 'partial' and not zoned)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_a_filter_count_by_another_table_s_date_is_refused(source, tmp_path):
    """An entity filter counting timed products by their orders' date is
    refused: rows with a date of their own count by it.

    Assumptions:
    - `products` and `orders` each have a time column.
    """
    data = {
        'users': pd.DataFrame({'uid': [1, 2, 3], 'age': [30, 40, 50]}),
        'orders': pd.DataFrame(
            {
                'oid': [1, 2, 3, 4],
                'uid': [1, 2, 3, 3],
                'pid': [1, 2, 1, 2],
                'at': pd.to_datetime(
                    ['2024-01-20', '2024-01-20', '2024-03-20', '2024-02-14']
                ),
            }
        ),
        'products': pd.DataFrame(
            {
                'pid': [1, 2],
                'bid': [1, 2],
                'created': pd.to_datetime(['2024-01-01'] * 2),
            }
        ),
        'brands': pd.DataFrame({'bid': [1, 2], 'country': ['US', 'DE']}),
    }
    context = (
        nullcontext(
            PartialPartnerSource(
                {
                    name: pa.Table.from_pandas(frame)
                    for name, frame in data.items()
                }
            )
        )
        if source == 'partial'
        else opened(source, data, tmp_path)
    )
    with context as db:
        given = dict(
            primary_keys={
                'users': 'uid',
                'orders': 'oid',
                'products': 'pid',
                'brands': 'bid',
            },
            time_columns={'orders': 'at', 'products': 'created'},
            relationships=[
                Relationship('orders', 'uid', 'users', 'uid'),
                Relationship('orders', 'pid', 'products', 'pid'),
                Relationship('products', 'bid', 'brands', 'bid'),
            ],
        )
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        query = PredictiveQuery(
            'PREDICT users.age FOR EACH users.uid WHERE COUNT(orders.uid -> '
            'orders.pid -> products.pid -> products.* '
            "WHERE brands.country = 'US', -INF, 0, days ON orders.at) > 0",
            schema,
        )
        with pytest.raises(StructuredDataError) as error:
            query.labels(3, anchor_time=pd.Timestamp('2024-03-01'))
    assert error.value.details['reason'] == (
        'PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE'
    )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_dated_value_routes_keep_both_signs_of_zero(source, tmp_path):
    """For each value of `score`, -0.0 and 0.0 are one value, whose label
    adds up the amounts of both.

    Assumptions:
    - `score` is declared categorical, so its values name groups.
    """
    import test_per_value_entities as fixture

    data = {
        'customers': fixture.customers(),
        'transactions': fixture.transactions(),
    }
    context = (
        nullcontext(
            PartialPartnerSource(
                {
                    name: pa.Table.from_pandas(frame)
                    for name, frame in data.items()
                }
            )
        )
        if source == 'partial'
        else opened(source, data, tmp_path)
    )
    with context as db:
        given = dict(
            primary_keys=fixture.KEYS,
            time_columns=fixture.TIMES,
            relationships=[fixture.LINK],
        )
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        schema['customers']['score'].stype = 'categorical'
        request, _ = fixture.materialize(
            fixture.SUM_PER_CITY + 'customers.score', schema, [1.5]
        )
    labels = fixture.labels_of(request)
    assert labels.label.tolist() == fixture.expected(labels, 'score')
    assert labels.loc[labels.entity == 0.0, 'label'].tolist() == [148.0]


def test_a_custom_source_s_score_is_refused_until_declared_to_name_groups():
    """On a custom source, `FOR EACH customers.score` is refused while the
    score is read as numerical, saying to declare its semantic type.

    Assumptions:
    - The source infers the float `score` numerical.
    """
    import test_per_value_entities as fixture

    tables = {
        'customers': pa.Table.from_pandas(fixture.customers()),
        'transactions': pa.Table.from_pandas(fixture.transactions()),
    }
    schema = Schema.from_source(
        PartialPartnerSource(tables),
        primary_keys=fixture.KEYS,
        time_columns=fixture.TIMES,
        relationships=[fixture.LINK],
    )
    fixture.assert_no_groups(
        fixture.SUM_PER_CITY + 'customers.score',
        schema,
        'customers.score',
        'numerical',
    )


@pytest.mark.parametrize(
    'source', ['frames', 'duckdb', 'sqlite', 'partial', 'optimized']
)
def test_a_timed_bridge_does_not_gate_the_sales_it_links(source, tmp_path):
    """Each example's label is the sales in its own window, whenever its
    promotion's link to them is dated.

    Assumptions:
    - A middle table's time plays no part: the bridge's dates, February
      15 and 20, gate no sale, so the window of February 1 counts the
      sales of February 2 to 8 for both promotions.
    """
    sales = pd.DataFrame(
        {
            'sale_id': range(90),
            'at': pd.date_range('2024-01-01', periods=90),
            'amount': [1] * 90,
        }
    )
    data = {
        'promotions': pd.DataFrame({'promotion_id': [1, 2]}),
        'sales': sales,
        # Both promotions reach every sale; each association has a date.
        'links': pd.DataFrame(
            {
                'sale_id': list(range(90)) * 2,
                'promotion_id': [1] * 90 + [2] * 90,
                'linked_at': [pd.Timestamp('2024-02-15')] * 90
                + [pd.Timestamp('2024-02-20')] * 90,
            }
        ),
    }
    given = {
        'primary_keys': {'promotions': 'promotion_id', 'sales': 'sale_id'},
        'time_columns': {'sales': 'at', 'links': 'linked_at'},
        'relationships': [
            Relationship('links', 'promotion_id', 'promotions', 'promotion_id'),
            Relationship('links', 'sale_id', 'sales', 'sale_id'),
        ],
    }
    tables = {name: pa.Table.from_pandas(frame) for name, frame in data.items()}
    custom = (
        PartialPartnerSource(tables)
        if source == 'partial'
        else OptimizedSource(tables, paths=True, extra=True)
        if source == 'optimized'
        else None
    )
    context = nullcontext(custom) if custom else opened(source, data, tmp_path)
    with context as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        path = 'links.promotion_id -> links.sale_id -> sales.sale_id -> '
        query = PredictiveQuery(
            f'PREDICT SUM({path}sales.amount, 0, 7, days) '
            'FOR EACH promotions.promotion_id',
            schema,
        )
        labels = pd.concat(
            [
                query.labels(2, anchor_time=pd.Timestamp(anchor))
                for anchor in [
                    '2024-02-01',
                    '2024-02-15',
                    '2024-02-20',
                    '2024-03-01',
                ]
            ]
        )
        filtered = PredictiveQuery(
            query.text + f' WHERE COUNT({path}sales.*, -INF, 0, days) > 0',
            schema,
        ).labels(2, anchor_time=pd.Timestamp('2024-02-16'))
        assert filtered.set_index('ENTITY').TARGET.to_dict() == {
            1: 7.0,
            2: 7.0,
        }
        horizons = PredictiveQuery(
            f'PREDICT SUM({path}sales.amount, 0, 7, days) > 0 '
            f'AND SUM({path}sales.amount, 0, 30, days) > 0 '
            'FOR EACH promotions.promotion_id',
            schema,
        ).labels(2, anchor_time=pd.Timestamp('2024-02-01'))
        assert horizons.TARGET.tolist() == [True, True]
        request = query.materialize(
            indices=[1, 2],
            context_indices=[1, 2],
            num_context_samples=2,
            model=KumoRelational(),
            anchor_time=pd.Timestamp('2024-03-01'),
            context_anchor_time=pd.Timestamp('2024-02-01'),
            lag_timesteps=2,
        )
        for half in ('context', 'predict'):
            table = request.payloads[0][half]['instance_table']
            frame = pd.DataFrame(table['rows'], columns=table['columns'])
            for lag in ['__kumo_arl0__', '__kumo_arl1__']:
                assert frame[lag].tolist() == [7.0, 7.0]
    assert len(labels) == 8
    # Windows that end before a link's date and after it: both count.
    sides = set()
    for entity, anchor, target in zip(
        labels.ENTITY, labels.ANCHOR_TIMESTAMP, labels.TARGET, strict=True
    ):
        anchor = pd.Timestamp(anchor).tz_localize(None)
        linked = pd.Timestamp('2024-02-15' if entity == 1 else '2024-02-20')
        sides.add(linked <= anchor + pd.Timedelta(days=7))
        expected = int(
            (
                (sales['at'] > anchor)
                & (sales['at'] <= anchor + pd.Timedelta(days=7))
            ).sum()
        )
        assert target == expected, (source, entity, anchor, target, expected)
    assert sides == {False, True}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'sqlite', 'partial'])
def test_distinct_float_count_preserves_values_and_normalizes_zero(
    source, tmp_path
):
    data = {
        'users': pd.DataFrame({'uid': [1]}),
        'events': pd.DataFrame(
            {
                'eid': range(8),
                'uid': [1] * 8,
                'at': [
                    pd.Timestamp('2024-01-01'),
                    *pd.date_range('2024-01-02', periods=6),
                    pd.Timestamp('2024-02-02'),
                ],
                'value': [
                    999,
                    -0.0,
                    0.0,
                    float('nan'),
                    1.0,
                    1.0 + 2**-52,
                    float('inf'),
                    999,
                ],
            }
        ),
    }
    given = {
        'primary_keys': {'users': 'uid', 'events': 'eid'},
        'time_columns': {'events': 'at'},
        'relationships': [Relationship('events', 'uid', 'users', 'uid')],
    }
    context = (
        nullcontext(
            PartialPartnerSource(
                {
                    name: pa.Table.from_pandas(frame)
                    for name, frame in data.items()
                }
            )
        )
        if source == 'partial'
        else opened(source, data, tmp_path)
    )
    with context as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        labels = PredictiveQuery(
            'PREDICT COUNT_DISTINCT(events.value, 0, 30, days) FOR EACH users.uid',
            schema,
        ).labels(1, anchor_time=pd.Timestamp('2024-01-01'))
    assert labels.TARGET.tolist() == [4.0]
