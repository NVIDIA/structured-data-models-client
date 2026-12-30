# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import deepcopy

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import (
    KumoRelational,
    PredictionResult,
    PredictiveQuery,
    Relationship,
    Request,
    Schema,
    SDMClient,
    StructuredDataError,
)

QUERY = 'PREDICT Products.CategoryKey FOR EACH Products.ProductKey'


def catalog():
    return {
        'Products': pd.DataFrame(
            {
                'ProductKey': range(26),
                'CategoryKey': pd.Series(
                    [1, 2, 3] * 7 + [1, 2, 4, None, None], dtype='Int64'
                ),
                'SupplierKey': [1, 2] * 13,
                'Price': range(10, 36),
            }
        ),
        'Categories': pd.DataFrame(
            {'CategoryKey': [1, 2, 3, 4], 'Name': ['a', 'b', 'c', 'unseen']}
        ),
        'Suppliers': pd.DataFrame(
            {'SupplierKey': [1, 2], 'DefaultCategoryKey': [1, 4]}
        ),
    }


@contextmanager
def described(source, tables, tmp_path):
    connection = (
        nullcontext(
            PartialPartnerSource({n: arrow(t) for n, t in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    options = dict(
        primary_keys={
            'Products': 'ProductKey',
            'Categories': 'CategoryKey',
            'Suppliers': 'SupplierKey',
        },
        relationships=[
            Relationship(
                'Products', 'CategoryKey', 'Categories', 'CategoryKey'
            ),
            Relationship('Products', 'SupplierKey', 'Suppliers', 'SupplierKey'),
            Relationship(
                'Suppliers', 'DefaultCategoryKey', 'Categories', 'CategoryKey'
            ),
        ],
    )
    with connection as db:
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('rows_per_call', [1, 3])
def test_category_targets_hide_links_and_answers_for_every_example(
    source, rows_per_call, tmp_path
):
    tables = catalog()
    with described(source, tables, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[23, 24, 25],
            model=KumoRelational(),
            num_context_samples=100,
            num_neighbors=[100, 100, 100],
            rows_per_call=rows_per_call,
        )
        for payload in request.payloads:
            context = frame(payload['context']['instance_table'])
            assert set(context.__kumo_entity_ref_0) == set(range(23))
            assert set(context.TARGET) == {1, 2, 3}
            assert set(payload['task']['target']['classes']) == {'1', '2', '3'}
            for row in context.itertuples(index=False, name=None):
                values = dict(zip(context.columns, row, strict=True))
                assert (
                    values['TARGET']
                    == tables['Products'].loc[
                        values['__kumo_entity_ref_0'], 'CategoryKey'
                    ]
                )
            for half in ('context', 'predict'):
                related = payload[half]['related_tables']
                assert 'CategoryKey' not in related['Products']['columns']
                assert 'Categories' in related
            for link in payload['schema']['relationships']:
                assert not (
                    link.get('source_table') == 'Products'
                    and 'CategoryKey' in link['source_columns']
                )
                assert not (
                    link.get('target_table') == 'Products'
                    and 'CategoryKey' in link['target_columns']
                )
        ordinary = PredictiveQuery(
            'PREDICT Products.Price FOR EACH Products.ProductKey', schema
        ).materialize(indices=[24], model=KumoRelational())
        assert any(
            link.get('source_table') == 'Products'
            and link['source_columns'] == ['CategoryKey']
            for link in ordinary.payloads[0]['schema']['relationships']
        )
        assert tables['Products'].CategoryKey.isna().sum() == 2


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_category_target_without_known_context_is_refused(source, tmp_path):
    tables = catalog()
    tables['Products']['CategoryKey'] = pd.Series([None] * 26, dtype='Int64')
    with described(source, tables, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as caught:
            PredictiveQuery(QUERY, schema).materialize(
                indices=[24], model=KumoRelational()
            )
    assert caught.value.code == 'INVALID_REQUEST'
    assert (
        'label' in str(caught.value).lower()
        or 'context' in str(caught.value).lower()
    )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_single_category_context_keeps_the_relational_model_error(
    source, tmp_path, requests_mock
):
    tables = catalog()
    tables['Products']['CategoryKey'] = pd.Series(
        [1] * 24 + [None, None], dtype='Int64'
    )
    with described(source, tables, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[24, 25], model=KumoRelational()
        )
        assert request.payloads[0]['task']['target']['classes'] == ['1']
        with SDMClient('http://localhost', max_retries=0) as client:
            with pytest.raises(
                StructuredDataError, match='at least two classes'
            ):
                client.predict(request, model=KumoRelational())
    assert not requests_mock.called


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('category', ['CategoryKey', 'CategoryKey' * 20])
def test_category_target_removes_combined_links(source, category, tmp_path):
    tables = {
        'Products': pd.DataFrame(
            {
                'ProductKey': range(60),
                category: [i % 3 for i in range(60)],
                'Region': [i % 2 for i in range(60)],
                'Price': range(100, 160),
            }
        ),
        'Categories': pd.DataFrame(
            {
                category: [i % 3 for i in range(6)],
                'Region': [i % 2 for i in range(6)],
                'Name': [str(i) for i in range(6)],
            }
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
            primary_keys={
                'Products': 'ProductKey',
                'Categories': (category, 'Region'),
            },
            relationships=[
                Relationship(
                    'Products',
                    {category: category, 'Region': 'Region'},
                    'Categories',
                )
            ],
        )
        schema = (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        request = PredictiveQuery(
            f'PREDICT Products.{category} FOR EACH Products.ProductKey', schema
        ).materialize(
            indices=[3, 11], model=KumoRelational(), num_context_samples=8
        )
        payload = request.payloads[0]
        for half in ('context', 'predict'):
            related = payload[half]['related_tables']
            assert set(related['Products']['columns']) == {
                'ProductKey',
                'Region',
                'Price',
                'instance_id',
            }
            assert 'Categories' not in related
        assert not any(
            link.get('source_table') == 'Products'
            and link.get('target_table') == 'Categories'
            for link in payload['schema']['relationships']
        )


def test_a_primary_key_component_cannot_be_its_own_answer():
    products = pd.DataFrame(
        {
            'ProductKey': range(30),
            'CategoryKey': [i % 3 for i in range(30)],
            'Price': range(30),
        }
    )
    schema = Schema.from_data(
        {'Products': products},
        primary_keys={'Products': ('ProductKey', 'CategoryKey')},
    )
    with pytest.raises(StructuredDataError, match='primary key|primary-key'):
        PredictiveQuery(
            'PREDICT Products.CategoryKey FOR EACH Products.(ProductKey, CategoryKey)',
            schema,
        ).materialize(
            indices=[(3, 0)], model=KumoRelational(), num_context_samples=8
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_reverse_links_and_cycles_cannot_reintroduce_the_category_answer(
    source, tmp_path
):
    """No link brings the target back into the model's input: a link into
    `Products.CategoryKey` is refused, as it is neither a key nor declared
    unique, and a cycle of suppliers leaves the answer out.

    Assumptions:
    - `Suppliers.OtherSupplierKey` points each supplier at the other.
    """
    tables = catalog()
    tables['Suppliers']['OtherSupplierKey'] = [2, 1]
    with described(source, tables, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as refused:
            schema.with_relationship(
                Relationship(
                    'Categories', 'CategoryKey', 'Products', 'CategoryKey'
                )
            )
        assert refused.value.details['reason'] == 'not_the_key'
        schema = schema.with_relationship(
            Relationship(
                'Suppliers', 'OtherSupplierKey', 'Suppliers', 'SupplierKey'
            )
        )
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[23, 24, 25],
            context_indices=list(range(26)),
            num_context_samples=100,
            model=KumoRelational(),
            rows_per_call=1,
            num_neighbors=[100] * 5,
        )
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert set(context.__kumo_entity_ref_0) == set(range(23))
        assert set(context.TARGET) == {1, 2, 3}
        assert set(payload['task']['target']['classes']) == {'1', '2', '3'}
        for side in ('context', 'predict'):
            related = payload[side]['related_tables']
            assert 'CategoryKey' not in related['Products']['columns']
            assert 'Categories' in related
        for edge in payload['schema']['relationships']:
            assert not (
                edge.get('source_table') == 'Products'
                and 'CategoryKey' in edge['source_columns']
            )
            assert not (
                edge.get('target_table') == 'Products'
                and 'CategoryKey' in edge['target_columns']
            )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('kind', ['integer', 'float', 'text'])
def test_original_category_labels_survive_saved_batched_requests_and_results(
    source, kind, tmp_path, requests_mock
):
    values = {
        'integer': [2**53 + 1, 2**53 + 3, 2**53 + 5, 2**53 + 7],
        'float': [16777217.0, 16777219.0, 16777221.0, 16777223.0],
        'text': ['01', '1', 'x|y', 'unseen'],
    }[kind]
    tables = catalog()
    dtype = {'integer': 'Int64', 'float': 'Float64', 'text': 'string'}[kind]
    for table, column in (
        ('Products', 'CategoryKey'),
        ('Categories', 'CategoryKey'),
        ('Suppliers', 'DefaultCategoryKey'),
    ):
        tables[table][column] = pd.Series(
            [
                None if pd.isna(v) else values[int(v) - 1]
                for v in tables[table][column]
            ],
            dtype=dtype,
        )
    with described(source, tables, tmp_path) as schema:
        q = PredictiveQuery(QUERY, schema)
        labels = q.labels(100)
        assert set(labels.TARGET) == set(values)
        request = q.materialize(
            indices=[23, 24, 25],
            model=KumoRelational(),
            num_context_samples=100,
            rows_per_call=2,
        )
        for payload in request.payloads:
            assert set(payload['task']['target']['classes']) == {
                str(v) for v in values[:3]
            }
            assert set(
                map(str, frame(payload['context']['instance_table']).TARGET)
            ) == {str(v) for v in values[:3]}
        restored = Request.materialized(
            payloads=deepcopy(request._envelopes),
            schema=request.schema,
            query=request.query,
            indices=[],
        )
        if source == 'frames':
            restored = pickle.loads(pickle.dumps(restored))

        expected = {23 + i: value for i, value in enumerate(values[:3])}

        def answer(posted, _context):
            payload = posted.json()
            rows = frame(payload['predict']['instance_table'])
            return {
                'object': 'prediction.response',
                'id': 'category-identity',
                'model': 'kumo-relational',
                'metadata': {},
                'predictions': [
                    {
                        'id': str(row.instance_id),
                        'row_index': int(i),
                        'prediction': str(
                            expected[int(row['__kumo_entity_ref_0'])]
                        ),
                        'probabilities': {
                            str(v): float(
                                str(v)
                                == str(
                                    expected[int(row['__kumo_entity_ref_0'])]
                                )
                            )
                            for v in values[:3]
                        },
                    }
                    for i, row in reversed(list(rows.iterrows()))
                ],
            }

        requests_mock.post('http://localhost/v1/predictions', json=answer)
        with SDMClient('http://localhost', max_retries=0) as client:
            direct = client.predict(request, model=KumoRelational())
            saved = client.predict(restored, model=KumoRelational())
        for result, repeats in [
            (direct, 1),
            (saved, 1),
            (PredictionResult.merge([direct, saved]), 2),
        ]:
            assert Counter(
                (item.id, item.prediction) for item in result.items
            ) == Counter(list(expected.items()) * repeats)
            assert Counter(
                result.to_pandas()[['id', 'prediction']].itertuples(
                    index=False, name=None
                )
            ) == Counter(list(expected.items()) * repeats)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('pick', ['FIRST', 'LAST'])
def test_picked_float_product_ids_remain_distinct_classes(
    source, pick, tmp_path
):
    from customer_journeys import ANCHOR, purchases
    from customer_journeys import described as purchase_schema

    tables = purchases()
    values = {101: 16777217.0, 202: 16777219.0, 303: 16777221.0}
    for table in ('Products', 'Sales'):
        tables[table]['ProductKey'] = tables[table].ProductKey.map(values)
    with purchase_schema(source, tables, tmp_path) as schema:
        query = PredictiveQuery(
            f'PREDICT {pick}(Sales.ProductKey, 0, 30, days) FOR EACH Customers.CustomerKey',
            schema,
        )
        labels = query.labels(100, anchor_time=ANCHOR)
        assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
            i: values[[101, 202, 303][i % 3]] for i in range(24)
        }
