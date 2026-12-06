# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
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
