# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
import warnings
from contextlib import contextmanager, nullcontext

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource
from generated_sources import arrow, opened
from test_path_choice import ANCHOR

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

LINK = Relationship('Sales', 'ProductCode', 'Products', 'ProductCode')
QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Products.ProductKey'

# Every test here follows `LINK`, to a column that is not the key.
pytestmark = pytest.mark.xfail(
    strict=True,
    reason=(
        'Waits for a link to a column declared unique to be allowed as a '
        'step of a written route.'
    ),
)


def shop():
    return {
        'Products': pd.DataFrame(
            {
                'ProductKey': range(100, 130),
                'ProductCode': pd.Series(range(30), dtype='Int64'),
                'Color': ['red', 'blue'] * 15,
            }
        ),
        'Sales': pd.DataFrame(
            {
                'SaleKey': range(180),
                'ProductCode': pd.Series(list(range(30)) * 6, dtype='Int64'),
                'Amount': [2.0, 3.0, 5.0, 7.0, 11.0, 13.0] * 30,
                'OrderDate': pd.to_datetime(
                    [
                        '2024-01-01',
                        '2024-03-01',
                        '2024-04-01',
                        '2024-04-02',
                        '2024-05-01',
                        '2024-05-02',
                    ]
                ).repeat(30),
            }
        ),
    }


@contextmanager
def schema_for(source, tables, tmp_path):
    connection = (
        nullcontext(
            PartialPartnerSource({name: arrow(t) for name, t in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    with connection as db:
        options = dict(
            primary_keys={'Products': 'ProductKey', 'Sales': 'SaleKey'},
            time_columns={'Sales': 'OrderDate'},
            relationships=[LINK],
        )
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


def labels(schema, query=QUERY):
    frame = PredictiveQuery(query, schema).labels(1000, anchor_time=ANCHOR)
    return {int(row.ENTITY): float(row.TARGET) for row in frame.itertuples()}


def test_shared_unique_parent_is_checked_once_per_request_and_refreshed():
    from sdm_client.provider import Scan

    class Observed(PartialPartnerSource):
        def __init__(self, data):
            super().__init__(data)
            self.validation_reads = []

        def answer(self, request, expected):
            if (
                isinstance(request, Scan)
                and request.table.table == 'Products'
                and tuple(request.columns) == ('ProductCode',)
                and not request.filters
                and request.limit is not None
                and request.limit > 1000
            ):
                self.validation_reads.append(request)
            return super().answer(request, expected)

    data = shop()
    data['Returns'] = data['Sales'].copy()
    source = Observed({name: arrow(table) for name, table in data.items()})
    other = Relationship('Returns', 'ProductCode', 'Products', 'ProductCode')
    schema = (
        Schema.from_source(
            source,
            primary_keys={
                'Products': 'ProductKey',
                'Sales': 'SaleKey',
                'Returns': 'SaleKey',
            },
            time_columns={'Sales': 'OrderDate', 'Returns': 'OrderDate'},
            relationships=[LINK, other],
        )
        .with_unique_relationship(LINK)
        .with_unique_relationship(other)
    )
    source.validation_reads.clear()
    assert len(labels(schema)) == 30
    assert len(source.validation_reads) == 1
    changed = data['Products'].copy()
    changed.loc[0, 'ProductCode'] = changed.loc[1, 'ProductCode']
    source.tables['Products'] = arrow(changed)
    with pytest.raises(StructuredDataError, match='more than one|unique'):
        labels(schema)
    assert len(source.validation_reads) == 2


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('broken_downstream', [False, True])
def test_explicit_unlinked_permission_preserves_required_downstream_path(
    source, broken_downstream, tmp_path
):
    from test_linked_dates import described

    data = shop()
    data['Products']['CategoryKey'] = [i % 3 for i in range(30)]
    data['Categories'] = pd.DataFrame({'CategoryKey': range(4)})
    orphan = data['Sales'].iloc[[120]].copy()
    orphan['SaleKey'] = 999
    orphan['ProductCode'] = 999
    orphan['Amount'] = 999_999.0
    data['Sales'] = pd.concat([data['Sales'], orphan], ignore_index=True)
    if broken_downstream:
        data['Products'].loc[0, 'CategoryKey'] = 999
    options = dict(
        primary_keys={
            'Products': 'ProductKey',
            'Sales': 'SaleKey',
            'Categories': 'CategoryKey',
        },
        time_columns={'Sales': 'OrderDate'},
        relationships=[
            LINK,
            Relationship(
                'Products', 'CategoryKey', 'Categories', 'CategoryKey'
            ),
        ],
    )
    with described(source, data, options, tmp_path) as schema:
        strict = schema.with_unique_relationship(LINK, allow_unlinked=True)
        query = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Categories.CategoryKey',
            strict,
        )
        if broken_downstream:
            with pytest.raises(StructuredDataError, match='reach'):
                query.labels(100, anchor_time=ANCHOR)
        else:
            with pytest.warns(UserWarning, match='unlinked'):
                got = query.labels(100, anchor_time=ANCHOR)
            assert got.set_index('ENTITY').TARGET.to_dict() == {
                0: 90.0,
                1: 140.0,
                2: 180.0,
                3: 0.0,
            }


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('codes', ['integer', 'text', 'widened'])
def test_unique_alternate_key_preserves_product_ids_totals_and_filters(
    source, codes, tmp_path
):
    tables = shop()
    if codes == 'text':
        for table in tables.values():
            table['ProductCode'] = 'p' + table['ProductCode'].astype('string')
    elif codes == 'widened':
        tables['Products']['ProductCode'] = tables['Products'][
            'ProductCode'
        ].astype('int32')
        tables['Sales']['ProductCode'] = tables['Sales']['ProductCode'].astype(
            'float64'
        )
    with schema_for(source, tables, tmp_path) as original:
        strict = original.with_unique_relationship(LINK)
        expected = {
            100 + i: 2 * [2.0, 3.0, 5.0, 7.0, 11.0, 13.0][i % 6]
            for i in range(30)
        }
        assert labels(strict) == expected
        assert strict['Products'].primary_key == 'ProductKey'
        filtered = QUERY.replace(
            'Sales.Amount,', "Sales.Amount WHERE Products.Color = 'red',"
        )
        assert labels(strict, filtered) == {
            key: value if key % 2 == 0 else 0.0
            for key, value in expected.items()
        }
        assert labels(original) == expected


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_unique_relationship_is_checked_on_both_materialization_routes(
    source, tmp_path
):
    from sdm_client import RelationalTask

    tables = shop()
    tables['Sales'].loc[0, 'ProductCode'] = 999
    with schema_for(source, tables, tmp_path) as original:
        strict = original.with_unique_relationship(LINK)
        context = pd.DataFrame(
            {
                'ENTITY': [100, 101],
                'TARGET': [4.0, 6.0],
                'ANCHOR_TIMESTAMP': [ANCHOR] * 2,
            }
        )
        predict = pd.DataFrame({'ENTITY': [102], 'ANCHOR_TIMESTAMP': [ANCHOR]})
        for make in (
            lambda: PredictiveQuery(QUERY, strict).materialize(
                indices=[100], anchor_time=ANCHOR
            ),
            lambda: strict.materialize_examples(
                RelationalTask('regression', 'Products'), context, predict
            ),
        ):
            with pytest.raises(StructuredDataError, match='1 unmatched'):
                make()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'invalid', ['duplicate', 'missing', 'missing_time', 'unmatched']
)
def test_unique_relationship_rejects_ambiguous_or_unlinked_sales(
    source, invalid, tmp_path
):
    tables = shop()
    if invalid == 'duplicate':
        tables['Products'].loc[1, 'ProductCode'] = 0
    else:
        tables['Sales'].loc[0, 'ProductCode'] = (
            pd.NA if invalid in ('missing', 'missing_time') else 999
        )
        if invalid == 'missing_time':
            tables['Sales'].loc[0, 'OrderDate'] = pd.NaT
    with schema_for(source, tables, tmp_path) as original:
        strict = original.with_unique_relationship(LINK)
        with pytest.raises(StructuredDataError) as error:
            labels(strict)
        assert error.value.code == 'INVALID_REQUEST'
        assert 'Products.ProductCode' in str(error.value)
        assert (
            'more than one row'
            if invalid == 'duplicate'
            else 'Sales.ProductCode'
        ) in str(error.value)
        assert labels(original)


@pytest.mark.parametrize('source', SOURCES)
def test_explicitly_unlinked_sales_are_reported_and_contribute_to_no_product(
    source, tmp_path
):
    tables = shop()
    tables['Sales'].loc[90, 'ProductCode'] = pd.NA
    tables['Sales'].loc[91, 'ProductCode'] = 999
    with schema_for(source, tables, tmp_path) as original:
        allowed = original.with_unique_relationship(LINK, allow_unlinked=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            actual = labels(allowed)
        expected = {
            100 + i: 2 * [2.0, 3.0, 5.0, 7.0, 11.0, 13.0][i % 6]
            for i in range(30)
        }
        expected[100] = 2.0
        expected[101] = 3.0
        assert actual == expected
        notices = [
            str(w.message)
            for w in caught
            if 'contribute to no' in str(w.message)
        ]
        assert len(notices) == 1
        assert '1 missing' in notices[0] and '1 unmatched' in notices[0]
        assert (
            'Sales.ProductCode' in notices[0]
            and 'Products.ProductCode' in notices[0]
        )


def test_unique_relationship_survives_schema_edits_and_serialization(tmp_path):
    tables = shop()
    tables['Products'].loc[1, 'ProductCode'] = 0
    with schema_for('frames', tables, tmp_path) as original:
        strict = original.with_unique_relationship(LINK)
        for copy in (
            strict.snapshot(),
            pickle.loads(pickle.dumps(strict)),
            strict.infer_links(),
            strict.with_relationship(LINK),
        ):
            with pytest.raises(StructuredDataError, match='more than one row'):
                labels(copy)
        restored = strict.without_relationship(LINK).with_relationship(LINK)
        assert labels(restored)
        strict.relationships = []
        assert labels(strict.with_relationship(LINK))
        assert original.relationships == [LINK]
