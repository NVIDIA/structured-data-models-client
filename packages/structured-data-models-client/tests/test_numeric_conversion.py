# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review text amounts before they become inputs to a sum."""

import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_csv_identifiers import ANCHOR, GRAPH, QUERY
from test_linked_dates import described

import sdm_client as sdk


def test_conversion_keeps_offsets_and_requires_each_loss_to_be_approved():
    raw = pd.Series(
        [
            '\u00a0+.5 ',
            None,
            '\u00a0',
            'bad',
            '9007199254740993',
            '-2.50e1',
            '0.1',
        ],
        name='Amount',
        index=[7, 3, 3, 3, 1, 2, 5],
    )
    original = raw.copy()
    review = sdk.NumericConversion(raw)
    assert review.rejected == {3: 'bad'}
    assert review.rounded == {4: '9007199254740993', 6: '0.1'}
    with pytest.raises(ValueError, match='allow_missing'):
        review.accept(allow_rounding=True)
    with pytest.raises(ValueError, match='allow_rounding'):
        review.accept(allow_missing=True)
    with pytest.raises(TypeError):
        review.accept(allow_missing='false', allow_rounding=True)
    pd.testing.assert_series_equal(raw, original)
    raw.iloc[0] = '10'
    clean = review.accept(allow_missing=True, allow_rounding=True)
    expected = pd.Series(
        [0.5, None, None, None, 9007199254740992.0, -25.0, 0.1],
        name='Amount',
        index=original.index,
    )
    pd.testing.assert_series_equal(clean, expected)
    clean.iloc[0] = 123
    assert review.accept(allow_missing=True, allow_rounding=True).iloc[0] == 0.5


def test_preview_limits_display_only_and_nonfinite_text_cannot_escape():
    invalid = ['NA', 'NaN', 'inf', '1_0', '1e309', 'hidden', '1e-2147483648']
    raw = pd.Series(
        [*invalid, pd.NA, '1e-999', '9007199254740992'], dtype='string'
    )
    review = sdk.NumericConversion(raw)
    preview = review.preview()
    assert '7 rejected' in preview and '1 rounded' in preview
    assert '1e309' in preview and 'hidden' not in preview
    assert review.rejected == dict(enumerate(invalid))
    assert review.rounded == {8: '1e-999'}
    with pytest.raises(TypeError):
        review.rejected[3] = 'silent'
    with pytest.raises(TypeError):
        sdk.NumericConversion(pd.Series(['12', 5], dtype=object))


def sales():
    text = pd.Series(['12.5', None, 'bad', '-2.50', '99', '99'])
    review = sdk.NumericConversion(text)
    assert review.rejected == {2: 'bad'}
    assert '4 exact' in review.preview() and '1 blank' in review.preview()
    with pytest.raises(ValueError, match='allow_missing'):
        review.accept()
    return {
        'Customers': pd.DataFrame({'CustomerKey': [7]}),
        'Sales': pd.DataFrame(
            {
                'SaleKey': range(1, 7),
                'CustomerKey': [7] * 6,
                'Day': ANCHOR
                + pd.to_timedelta([1, 2, 3, 4, -15, 32], unit='D'),
                'Amount': review.accept(allow_missing=True),
            }
        ),
    }


def check_total(schema):
    assert schema['Sales']['Amount'].stype == 'numerical'
    labels = sdk.PredictiveQuery(QUERY, schema).labels(10, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {7: 10.0}


@pytest.mark.parametrize('backend', SOURCES)
def test_sum_uses_only_accepted_amounts_in_the_window(backend, tmp_path):
    with described(backend, sales(), GRAPH, tmp_path) as schema:
        check_total(schema)
