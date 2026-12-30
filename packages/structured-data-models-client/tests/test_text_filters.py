# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Text predicates retain their meaning across source capabilities."""

import pytest
from customer_journeys import ANCHOR, SOURCES, described, purchases

from sdm_client import PredictiveQuery
from sdm_client.errors import StructuredDataError


@pytest.mark.parametrize('source', SOURCES)
def test_text_filters_preserve_case_nulls_and_query_scope(source, tmp_path):
    data = purchases()
    data['Products']['Name'] = ['shoe', 'SHOE', '雪靴']
    sales = data['Sales']
    sales['Channel'] = [
        ['web shop', 'WEB shop', None, ''][i % 4] for i in range(len(sales))
    ]
    with described(source, data, tmp_path) as schema:
        schema['Products']['Name'].stype = 'text'
        for condition, count in [
            ("Sales.Channel CONTAINS 'web'", 1),
            ("Sales.Channel LIKE '%shop%'", 2),
            ("Sales.Channel LIKE 'web%'", 1),
            ("Sales.Channel LIKE '%shop'", 2),
            ("Sales.Channel NOT LIKE '%web%'", 2),
            ("NOT (Sales.Channel CONTAINS 'web')", 3),
            ("Sales.Channel CONTAINS ''", 3),
            ("Sales.Channel LIKE '%'", 3),
            ('Sales.Channel IS NULL', 1),
        ]:
            query = PredictiveQuery(
                f'PREDICT COUNT(Sales.* WHERE {condition}, 0, 30, days) '
                'FOR EACH Customers.CustomerKey',
                schema,
            )
            labels = query.labels(100, anchor_time=ANCHOR)
            assert labels.set_index('ENTITY').TARGET.to_dict() == dict.fromkeys(
                range(24), count
            ), condition
        for text, remainder in [('shoe', 0), ('SHOE', 1), ('靴', 2)]:
            condition = f"Products.Name CONTAINS '{text}'"
            query = PredictiveQuery(
                'PREDICT SUM(Sales.Amount, 0, 30, days) '
                'FOR EACH Customers.CustomerKey WHERE '
                f'COUNT(Sales.* WHERE {condition}, -INF, 0, days) > 0',
                schema,
            )
            labels = query.labels(100, anchor_time=ANCHOR)
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                customer: (customer + 1) * 13.0
                for customer in range(24)
                if customer % 3 == remainder
            }
            query = PredictiveQuery(
                f'PREDICT SUM(Sales.Amount WHERE {condition}, 0, 30, days) '
                'FOR EACH Customers.CustomerKey',
                schema,
            )
            labels = query.labels(100, anchor_time=ANCHOR)
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                customer: (customer + 1) * 13.0
                if customer % 3 == remainder
                else 0.0
                for customer in range(24)
            }


@pytest.mark.parametrize('pattern', ['sh%oe%', '%sh_oe%', '%shoe\\%%'])
def test_unsupported_like_patterns_fail_without_changing_meaning(
    pattern, tmp_path
):
    with described('frames', purchases(), tmp_path) as schema:
        with pytest.raises(StructuredDataError, match='LIKE'):
            PredictiveQuery(
                f"PREDICT COUNT(Sales.* WHERE Products.Kind LIKE '{pattern}', 0, 30, days) "
                'FOR EACH Customers.CustomerKey',
                schema,
            ).labels(100, anchor_time=ANCHOR)
