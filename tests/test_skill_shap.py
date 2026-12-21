# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the SHAP reference's helper; no endpoint or model weights needed.

The optional SHAP test exercises integration with simulated predictions, not
live model behavior. Install shap and matplotlib to include it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sdm_api.generated.tfm_api import PredictionItem
from sdm_client import PredictionResult, Request, Schema

REFERENCE = Path(__file__).parents[1] / 'skills/sdm-tabular/references/shap.md'


@pytest.fixture
def shap_helpers():
    namespace = {}
    blocks = re.findall(
        r'^```python\n(.*?)^```',
        REFERENCE.read_text(),
        re.MULTILINE | re.DOTALL,
    )
    assert blocks, 'The reference must contain its executable alignment helper'
    for block in blocks:
        exec(compile(block, str(REFERENCE), 'exec'), namespace)
    return namespace


@pytest.fixture
def aligned_output(shap_helpers):
    return shap_helpers['aligned_output']


@pytest.mark.parametrize('output', ['probability_malignant', 'prediction'])
def test_named_output_in_input_order(aligned_output, output):
    answers = pd.DataFrame(
        {'row_index': [2, 0, 1], output: [0.3, 0.1, 0.2]},
        index=[19, 7, 42],
    )
    actual = aligned_output(answers, 3, output)
    np.testing.assert_array_equal(actual, [0.1, 0.2, 0.3])
    assert actual.dtype == np.dtype(float)
    assert actual.shape == (3,)


@pytest.mark.parametrize(
    'indices', [[0, 0], [0], [0, 1, 2], [0, 2], [-1, 0], [0, None]]
)
def test_bad_row_identity_is_refused(aligned_output, indices):
    answers = pd.DataFrame(
        {'row_index': indices, 'prediction': np.ones(len(indices))}
    )
    with pytest.raises(ValueError):
        aligned_output(answers, 2, 'prediction')


@pytest.mark.parametrize('value', [None, np.nan, np.inf, -np.inf])
def test_nonfinite_output_is_refused(aligned_output, value):
    answers = pd.DataFrame({'row_index': [0], 'prediction': [value]})
    with pytest.raises(ValueError, match='non-finite'):
        aligned_output(answers, 1, 'prediction')


def test_missing_selected_output_is_not_invented(aligned_output):
    answers = pd.DataFrame({'row_index': [0], 'probability_benign': [0.9]})
    with pytest.raises(KeyError):
        aligned_output(answers, 1, 'probability_malignant')


def test_missing_row_identity_is_refused(aligned_output):
    with pytest.raises(KeyError):
        aligned_output(pd.DataFrame({'prediction': [1.0]}), 1, 'prediction')


def test_shap_with_sdk_containers_and_simulated_predictions(aligned_output):
    """A real permutation explainer, but deliberately not a real model test."""
    shap = pytest.importorskip('shap')
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    context = pd.DataFrame(
        {
            'age': [20.0, 40.0, 60.0],
            'spend': [10.0, 30.0, 20.0],
            'churn': ['no', 'yes', 'no'],
        }
    )
    names = ['age', 'spend']
    background = context[names]
    rows = pd.DataFrame({'age': [30.0, 50.0], 'spend': [15.0, 25.0]})
    calls = []

    def score(values):
        frame = pd.DataFrame(values, columns=names).reset_index(drop=True)
        request = Request(
            context=context,
            predict=frame,
            target='churn',
            task='classification',
        )
        pd.testing.assert_frame_equal(request.context.instance_table, context)
        pd.testing.assert_frame_equal(request.predict.instance_table, frame)
        assert 'churn' not in frame
        calls.append(len(frame))
        # A deterministic formula with a known independent-background answer.
        probability = frame['age'] / 100 + frame['spend'] / 1000
        result = PredictionResult(
            model='kumo-tabular',
            request_id='simulated',
            items=[
                PredictionItem(row_index=i, probabilities={'yes': float(p)})
                for i, p in reversed(list(enumerate(probability)))
            ],
            outputs=['probabilities'],
        )
        return aligned_output(result.to_pandas(), len(frame), 'probability_yes')

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(score, masker, algorithm='permutation', seed=42)
    explanation = explainer(
        rows, max_evals=4 * (2 * len(names) + 1), batch_size=2
    )
    expected = rows['age'].to_numpy() / 100 + rows['spend'].to_numpy() / 1000
    assert explanation.values.shape == (2, 2)
    assert explanation.feature_names == names
    assert np.isfinite(explanation.values).all()
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1),
        expected,
        rtol=1e-8,
        atol=1e-10,
    )
    # Assert attribution values too: additivity alone could pass for wrong credit.
    expected_values = (rows - background.mean()).to_numpy() * [0.01, 0.001]
    np.testing.assert_allclose(
        explanation.values, expected_values, rtol=1e-8, atol=1e-10
    )
    shap.plots.waterfall(explanation[0], show=False)
    shap.plots.beeswarm(explanation, show=False)
    plt.close('all')
    assert len(calls) > 1


def test_shared_dtype_preserves_fractional_query(shap_helpers):
    shap = pytest.importorskip('shap')
    background = pd.DataFrame({'value': [10, 20]})
    rows = pd.DataFrame({'value': [15.75]})
    bg, query, decode = shap_helpers['masking_inputs'](background, rows, [])
    assert bg.dtype == query.dtype == np.dtype('float64')
    observed = []

    def score(masked):
        values = decode(masked)['value'].to_numpy()
        observed.extend(values)
        return values

    explanation = shap.Explainer(
        score,
        shap.maskers.Independent(bg),
        algorithm='permutation',
        seed=42,
    )(query, max_evals=12)
    assert 15.75 in observed
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1),
        [15.75],
        rtol=1e-8,
        atol=1e-10,
    )


def test_categories_decode_and_supplied_schema_survives_masking(shap_helpers):
    shap = pytest.importorskip('shap')
    context = pd.DataFrame(
        {
            'city': ['north', 'south', 'north'],
            'zip': [12345, 23456, 34567],
            'amount': [10.0, 20.0, 30.0],
            'churn': ['no', 'yes', 'no'],
        }
    )
    schema = Schema.from_data({'customers': context})
    schema['customers']['zip'].stype = 'categorical'
    names = ['city', 'zip', 'amount']
    background = context[names]
    rows = pd.DataFrame(
        {
            'city': ['east'],
            'zip': [45678],
            'amount': [15.75],
        }
    )
    bg, query, decode = shap_helpers['masking_inputs'](
        background,
        rows,
        ['city', 'zip'],
    )
    pd.testing.assert_frame_equal(decode(query), rows)
    observed = []

    def score(masked):
        frame = decode(masked)
        request = Request(
            context=context,
            predict=frame,
            target='churn',
            task='classification',
            schema=schema,
            entity_table='customers',
        )
        assert request.schema['customers']['zip'].stype == 'categorical'
        assert request.entity_table == 'customers'
        assert frame['city'].isin(['north', 'south', 'east']).all()
        assert frame['zip'].isin([12345, 23456, 34567, 45678]).all()
        assert pd.api.types.is_integer_dtype(frame['zip'].dtype)
        observed.extend(frame['city'])
        return (
            frame['city'].map({'north': 0.1, 'south': 0.2, 'east': 0.3})
            + frame['amount'] / 1000
        ).to_numpy()

    explanation = shap.Explainer(
        score,
        shap.maskers.Independent(bg, max_samples=len(bg)),
        algorithm='permutation',
        seed=42,
    )(query, max_evals=4 * (2 * len(names) + 1))
    assert 'east' in observed
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1),
        [0.31575],
        rtol=1e-8,
        atol=1e-10,
    )


def test_masking_rejects_lossy_integer_conversion(shap_helpers):
    background = pd.DataFrame({'value': [2**53 + 1]})
    rows = pd.DataFrame({'value': [15.75]})
    with pytest.raises(ValueError, match='exact float64'):
        shap_helpers['masking_inputs'](background, rows, [])


@pytest.mark.parametrize('large_input', ['background', 'query'])
def test_masking_rejects_lossy_integer_categories(shap_helpers, large_input):
    integers = pd.DataFrame({'category': pd.Categorical([2**53, 2**53 + 1])})
    floats = pd.DataFrame({'category': pd.Categorical([15.75])})
    background, rows = (
        (integers, floats)
        if large_input == 'background'
        else (floats, integers)
    )
    with pytest.raises(ValueError, match='exact float64'):
        shap_helpers['masking_inputs'](background, rows, ['category'])


def test_invalid_masked_category_code_is_refused(shap_helpers):
    background = pd.DataFrame({'city': ['north', 'south']})
    _, _, decode = shap_helpers['masking_inputs'](
        background,
        background.iloc[:1],
        ['city'],
    )
    for code in (-1, 0.5, 2, np.nan):
        with pytest.raises(ValueError, match='category code'):
            decode(np.array([[code]]))
