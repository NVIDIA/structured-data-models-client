# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A forecast asked with an assumption is refused before anything is read.

Each step of a forecast would be asked without the assumption, so
`FORECAST n TIMEFRAMES` beside `ASSUMING` is refused by the rule
`forecast_assuming`, on `materialize()` and on `labels()`. Each of the two
alone is still asked. The shop is `test_materialize_options`'s, asked as
the core's test asks it (`sdm-testkit/tests/forecast.rs`).
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from generated_sources import InMemorySource, arrow
from test_materialize_options import ANCHOR, AnchoredShop, _connection

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

FORECAST = (
    'PREDICT SUM(orders.price, 0, 7, days) FORECAST 2 TIMEFRAMES '
    'FOR EACH users.user_id'
)
ASSUMING = ' ASSUMING COUNT(orders.*, 0, 7, days) > 0'
SINGLE = 'PREDICT SUM(orders.price, 0, 7, days) FOR EACH users.user_id'
#: What the refusal says.
SAID = (
    'FORECAST and ASSUMING cannot be asked together: each step would be '
    'asked without the assumption. Ask each step as a query of its own, '
    'with one window and the ASSUMING clause'
)


class Recording(InMemorySource):
    """The shop as a source of the caller's own that lists each request."""

    def __init__(self) -> None:
        connection = _connection()
        super().__init__(
            {
                name: arrow(connection.table(name).df())
                for name in ('users', 'orders')
            }
        )
        self.asked: list[str] = []

    def answer(self, request: Any, expected: Any) -> Any:
        self.asked.append(request.name)
        return super().answer(request, expected)


def refused(call: str, query: PredictiveQuery) -> StructuredDataError:
    """What `call`, `labels` or `materialize`, of `query` is refused with."""
    with pytest.raises(StructuredDataError) as raised:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if call == 'labels':
                query.labels(10, anchor_time=ANCHOR)
            else:
                query.materialize(indices=[0, 1], anchor_time=ANCHOR)
    return raised.value


@pytest.mark.parametrize('call', ['labels', 'materialize'])
@pytest.mark.parametrize('route', ['duckdb', 'frames'])
def test_a_forecast_with_an_assumption_is_refused(
    call: str, route: str
) -> None:
    """`FORECAST n TIMEFRAMES` beside `ASSUMING` is refused by name, as an
    invalid request.

    Assumptions:
    - The shop, in DuckDB or as frames read from it, users 0 and 1.
    """
    error = refused(call, AnchoredShop(route, FORECAST + ASSUMING).query)

    assert error.code == 'INVALID_REQUEST'
    assert error.details['rule'] == 'forecast_assuming'
    assert SAID in str(error)


@pytest.mark.parametrize('call', ['labels', 'materialize'])
def test_a_forecast_with_an_assumption_reads_nothing(call: str) -> None:
    """The refusal comes before the source is asked anything.

    Assumptions:
    - The shop as a source of the caller's own, described with its keys,
      dates and link; what it was asked while described is cleared.
    """
    source = Recording()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys={'users': 'user_id', 'orders': 'order_id'},
            time_columns={'users': None, 'orders': 'ts'},
            relationships=[
                Relationship('orders', 'user_id', 'users', 'user_id')
            ],
        )
    source.asked.clear()

    error = refused(call, PredictiveQuery(FORECAST + ASSUMING, schema))

    assert error.details['rule'] == 'forecast_assuming'
    assert source.asked == []


@pytest.mark.parametrize('route', ['duckdb', 'frames'])
@pytest.mark.parametrize(
    'query', [FORECAST, SINGLE + ASSUMING], ids=['forecast', 'assuming']
)
def test_a_forecast_or_an_assumption_alone_is_still_asked(
    query: str, route: str
) -> None:
    """A forecast with no assumption, and an assumption with one window,
    are each built as before.

    Assumptions:
    - The shop, in DuckDB or as frames read from it, users 0 and 1.
    """
    sent = AnchoredShop(route, query).sent(anchor_time=ANCHOR)

    assert sent['predict']['instance_table']['rows']
