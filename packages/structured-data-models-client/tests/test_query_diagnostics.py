# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Warnings explain the executed condition and errors offer usable corrections."""

import warnings

import pytest
from customer_journeys import ANCHOR, described, frame, materialized, purchases

from sdm_client import PredictiveQuery
from sdm_client.errors import StructuredDataError


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_negated_filter_notice_matches_labels_and_context(source, tmp_path):
    data = purchases()
    data['Sales']['Channel'] = [
        'web' if customer == 0 else 'store'
        for customer in data['Sales'].CustomerKey.fillna(-1)
    ]
    with described(source, data, tmp_path) as schema:
        for condition, ids, counted in [
            ("NOT (Sales.Channel = 'web')", set(range(1, 24)), 'NOT (COUNT('),
            ("NOT (NOT (Sales.Channel = 'web'))", {0}, 'COUNT('),
        ]:
            text = (
                'PREDICT SUM(Sales.Amount, 0, 30, days) '
                f'FOR EACH Customers.CustomerKey WHERE {condition}'
            )
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter('always')
                labels = PredictiveQuery(text, schema).labels(
                    100, anchor_time=ANCHOR
                )
            notices = [
                str(w.message)
                for w in said
                if 'can hold many rows' in str(w.message)
            ]
            assert len(notices) == 1
            assert counted in notices[0]
            if len(ids) > 1:
                assert "NOT (Sales.Channel = 'web')" in notices[0]
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                customer: (customer + 1) * 13.0 for customer in ids
            }
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter('always')
                request = materialized(text, schema, [23])
            assert [
                str(w.message)
                for w in said
                if 'can hold many rows' in str(w.message)
            ] == notices
            actual = set()
            for payload in request.payloads:
                actual.update(
                    frame(payload['context']['instance_table'])[
                        '__kumo_entity_ref_0'
                    ]
                )
            assert actual == ids


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_numeric_literal_error_has_a_specific_reason_and_working_correction(
    source, tmp_path
):
    data = purchases()
    data['Customers']['Age'] = [30, 40] * 12
    prefix = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey WHERE '
    with described(source, data, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as raised:
            PredictiveQuery(prefix + "Customers.Age = '30'", schema).labels(
                100, anchor_time=ANCHOR
            )
        error = raised.value
        assert error.code == 'INVALID_REQUEST'
        assert error.details['reason'] == 'PQL_TYPE_CONSTANT_MISMATCH'
        assert 'Customers.Age = 30' in str(error)
        assert 'Customers.Age = 30' in ' '.join(error.details['remedies'])
        corrected = PredictiveQuery(
            prefix + 'Customers.Age = 30', schema
        ).labels(100, anchor_time=ANCHOR)
        assert corrected.set_index('ENTITY').TARGET.to_dict() == {
            customer: (customer + 1) * 13.0 for customer in range(0, 24, 2)
        }


def test_missing_route_error_names_the_missing_path():
    """Cards and transactions are not linked: the query is refused as
    having no foreign key from transactions to cards.

    Assumptions:
    - Cards point at customers and transactions at merchants only.
    """
    from test_routes_that_meet_at_a_shared_parent import (
        CARDS_TO_CUSTOMERS,
        QUERY,
        TRANSACTIONS_TO_MERCHANTS,
        schema,
    )

    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(
            QUERY, schema([CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_MERCHANTS])
        ).labels(100, anchor_time=ANCHOR)
    error = raised.value
    assert error.code == 'INVALID_REQUEST'
    assert error.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'


def test_literal_corrections_preserve_supported_operators_and_numeric_syntax(
    tmp_path,
):
    data = purchases()
    data['Customers']['Age'] = [30, 40] * 12
    prefix = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey WHERE '
    with described('frames', data, tmp_path) as schema:
        for condition, correction in [
            ("Customers.Age = '1e20'", 'Customers.Age = 1e20'),
            ('Customers.Preference = 30', "Customers.Preference = '30'"),
            ('Customers.Preference > 30', None),
            ("Customers.Age = '9223372036854775809'", None),
        ]:
            with pytest.raises(StructuredDataError) as raised:
                PredictiveQuery(prefix + condition, schema).labels(
                    100, anchor_time=ANCHOR
                )
            error = raised.value
            assert error.code == 'INVALID_REQUEST'
            if correction is None:
                assert not error.details.get('remedies')
                assert 'Did you forget to add quotes?' not in str(error)
            else:
                (remedy,) = error.details['remedies']
                assert remedy == f'Use {correction}.'
                labels = PredictiveQuery(prefix + correction, schema).labels(
                    100, anchor_time=ANCHOR
                )
                assert labels.empty
