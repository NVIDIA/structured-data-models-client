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
from sdm_client import PredictionResult, Request

REFERENCE = Path(__file__).parents[1] / 'skills/sdm-tabular/references/shap.md'


@pytest.fixture
def aligned_output():
    namespace = {}
    blocks = re.findall(
        r'^```python\n(.*?)^```',
        REFERENCE.read_text(),
        re.MULTILINE | re.DOTALL,
    )
    assert blocks, 'The reference must contain its executable alignment helper'
    for block in blocks:
        exec(compile(block, str(REFERENCE), 'exec'), namespace)
    return namespace['aligned_output']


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
