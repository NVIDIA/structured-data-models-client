# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refusal says why in one word a program acts on: `error.reason`.

The reasons are the core's: `unknown_value`, `too_many_combinations`,
`not_enough_history` and `unsupported_theme`. A refusal none fits has
`None`. `details['reason']` keeps its own meaning beside it.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest
from customer_journeys import ANCHOR, PREDICT_AT, SUM, described, purchases

from sdm_client import (
    KumoRelational,
    MissingExtraError,
    NimRequestError,
    PredictiveQuery,
    StructuredDataError,
    UnknownModelError,
    UnsupportedRequestError,
)

ROUTES = ['frames', 'duckdb']
#: A sum per customer, which answers on the shop.
PER_CUSTOMER = SUM + 'Customers.CustomerKey'
#: A filter comparing text by order, which the model does not serve.
TEXT_ORDER = (
    "PREDICT SUM(Sales.Amount WHERE Products.Kind > 'a', 0, 30, days) "
    'FOR EACH Customers.CustomerKey'
)


def refused(call) -> StructuredDataError:
    """The error `call` raises."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(StructuredDataError) as refusal:
            call()
    return refusal.value


def materialize(query: str, schema, **options):
    """`query` materialized for the first customer, as `options` say."""
    given = {
        'indices': [0],
        'model': KumoRelational(),
        'anchor_time': PREDICT_AT,
        'context_anchor_time': ANCHOR,
        **options,
    }
    return lambda: PredictiveQuery(query, schema).materialize(**given)


@pytest.mark.parametrize('route', ROUTES)
def test_a_key_not_in_the_table_is_an_unknown_value(route, tmp_path):
    """An index no customer holds is refused as an unknown value;
    `details['reason']` still names the rule.

    Assumptions:
    - No customer has the key 999.
    """
    with described(route, purchases(), tmp_path) as schema:
        error = refused(materialize(PER_CUSTOMER, schema, indices=[999]))
    assert error.reason == 'unknown_value'
    assert error.details['reason'] == 'not_in_table'


@pytest.mark.parametrize('route', ROUTES)
def test_an_anchor_before_the_data_has_not_enough_history(route, tmp_path):
    """An anchor before the first sale is refused for want of history.

    Assumptions:
    - The first sale is in late 2023; the anchor is in 2020.
    """
    with described(route, purchases(), tmp_path) as schema:
        error = refused(
            materialize(
                PER_CUSTOMER, schema, anchor_time=pd.Timestamp('2020-01-01')
            )
        )
    assert error.reason == 'not_enough_history'


@pytest.mark.parametrize('route', ROUTES)
def test_a_part_the_model_does_not_serve_is_an_unsupported_theme(
    route, tmp_path
):
    """Text compared by order is refused as a theme the model does not
    serve, by `materialize` and by `labels`; `labels` keeps the code in
    `details['reason']`.

    Assumptions:
    - `Products.Kind` is text.
    """
    with described(route, purchases(), tmp_path) as schema:
        made = refused(materialize(TEXT_ORDER, schema))
        labelled = refused(
            lambda: PredictiveQuery(TEXT_ORDER, schema).labels(
                10, anchor_time=ANCHOR
            )
        )
    assert made.reason == 'unsupported_theme'
    assert labelled.reason == 'unsupported_theme'
    assert labelled.details['reason'] == 'PQL_MODEL_NO_STRING_COMPARISON'


def test_a_refusal_no_reason_fits_has_none():
    """A query that does not parse is refused with no reason.

    Assumptions:
    - The query misses the aggregation's closing parenthesis.
    """
    with described('frames', purchases(), None) as schema:
        error = refused(
            materialize(
                'PREDICT SUM(Sales.Amount, 0, 30, days '
                'FOR EACH Customers.CustomerKey',
                schema,
            )
        )
    assert error.code == 'INVALID_REQUEST'
    assert error.reason is None


def test_an_error_made_by_hand_has_no_reason_unless_given():
    """`reason` is `None` on an error built without one, and kept as given.

    Assumptions:
    - Errors are built directly.
    """
    assert StructuredDataError('no').reason is None
    given = StructuredDataError('no', reason='unknown_value')
    assert given.reason == 'unknown_value'
    assert given.details == {}


@pytest.mark.parametrize(
    'error',
    [
        UnsupportedRequestError('no'),
        MissingExtraError('relational', 'torch'),
        NimRequestError(500, code='INTERNAL', message='no'),
        UnknownModelError('kumo-x', ['kumo-relational']),
    ],
    ids=lambda error: type(error).__name__,
)
def test_every_error_class_has_a_reason(error):
    """Each public error class holds a reason, `None` when built by its
    own constructor.

    Assumptions:
    - None of these constructors takes a reason.
    """
    assert error.reason is None


@pytest.mark.parametrize('route', ROUTES)
def test_labels_of_an_anchor_before_the_data_have_not_enough_history(
    route, tmp_path
):
    """`labels` of an anchor before the first sale are refused for want of
    history, as `materialize` refuses them; `details['reason']` keeps the
    labels' own words.

    Assumptions:
    - The first sale is in late 2023; the anchor is in 2020.
    """
    with described(route, purchases(), tmp_path) as schema:
        error = refused(
            lambda: PredictiveQuery(PER_CUSTOMER, schema).labels(
                10, anchor_time=pd.Timestamp('2020-01-01')
            )
        )
    assert error.reason == 'not_enough_history'
    assert error.details['reason'] == 'anchor precedes available data'


def test_labels_with_no_entity_at_the_anchor_have_not_enough_history():
    """`labels` at an anchor before any customer joined are refused for
    want of history.

    Assumptions:
    - Frames. Every customer joined on 2030-01-01, and `joined` is the
      customers' time column; the anchor is `ANCHOR`, in 2024.
    """
    tables = purchases()
    tables['Customers']['joined'] = pd.Timestamp('2030-01-01')
    with described('frames', tables, None) as schema:
        schema['Customers'].time_column = 'joined'
        error = refused(
            lambda: PredictiveQuery(PER_CUSTOMER, schema).labels(
                10, anchor_time=ANCHOR
            )
        )
    assert error.reason == 'not_enough_history'
    assert error.details['reason'] == 'no entity is eligible at the anchor'


@pytest.mark.parametrize('route', ROUTES)
def test_labels_of_a_forecast_for_a_key_not_in_the_table_are_an_unknown_value(
    route, tmp_path
):
    """`labels` of a forecast for a customer the query names and the table
    does not hold are refused as an unknown value.

    Assumptions:
    - No customer has the key 99.
    """
    query = (
        'PREDICT SUM(Sales.Amount, 0, 7, days) FORECAST 2 TIMEFRAMES '
        'FOR Customers.CustomerKey = 99'
    )
    with described(route, purchases(), tmp_path) as schema:
        error = refused(
            lambda: PredictiveQuery(query, schema).labels(
                10, anchor_time=ANCHOR
            )
        )
    assert error.reason == 'unknown_value'
