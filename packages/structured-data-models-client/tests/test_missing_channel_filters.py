# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregation filters explicitly choose whether missing channels count."""

import pytest
from customer_journeys import ANCHOR, SOURCES, described, purchases

from sdm_client import PredictiveQuery


@pytest.mark.parametrize('source', SOURCES)
def test_missing_channels_are_an_explicit_filter_choice(source, tmp_path):
    data = purchases()
    sales = data['Sales']
    sales['Channel'] = [
        ['web', 'store', None, ''][i % 4] for i in range(len(sales))
    ]
    with described(source, data, tmp_path) as schema:
        for condition, count in [
            ("Sales.Channel = 'web'", 1),
            ("NOT (Sales.Channel = 'web')", 3),
            ("Sales.Channel != 'web'", 2),
            ("NOT (NOT (Sales.Channel = 'web'))", 1),
            ("Sales.Channel IS NOT NULL AND Sales.Channel != 'web'", 2),
            ("Sales.Channel IS NULL OR Sales.Channel != 'web'", 3),
        ]:
            labels = PredictiveQuery(
                f'PREDICT COUNT(Sales.* WHERE {condition}, 0, 30, days) '
                'FOR EACH Customers.CustomerKey',
                schema,
            ).labels(100, anchor_time=ANCHOR)
            assert len(labels) == 24, condition
            assert labels.set_index('ENTITY').TARGET.to_dict() == dict.fromkeys(
                range(24), count
            ), condition
