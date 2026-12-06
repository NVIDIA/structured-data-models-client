# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live smoke checks of requests with confirmed historical coverage."""

import math
import os

import pytest
from test_complete_context_windows import (
    COVERAGE,
    LATEST,
    check_examples,
    materialize,
    sales_data,
    schema_options,
)
from test_linked_dates import described

from sdm_client import KumoRelational, SDMClient

URL = os.environ.get('SDM_RELATIONAL_URL')
pytestmark = [
    pytest.mark.live_nim,
    pytest.mark.skipif(not URL, reason='set SDM_RELATIONAL_URL'),
]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_complete_context_period_reaches_the_model(source, tmp_path):
    data = sales_data()
    with described(source, data, schema_options(), tmp_path) as schema:
        request = materialize(schema, data_coverage=COVERAGE)
    check_examples(request, data['Sales'], LATEST, COVERAGE)
    with SDMClient(url=URL, timeout=600.0, max_retries=0) as client:
        assert client.health_ready()
        rows = client.predict(request, model=KumoRelational()).to_pandas()
    assert rows.id.astype(int).tolist() == [0, 1]
    assert all(math.isfinite(value) for value in rows.prediction)
