<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# SHAP: questions about Kumo Tabular predictions

Use this reference when a user asks which features raised or lowered a Kumo
Tabular score, wants SHAP plots, or wants to compare feature contributions
across rows. Produce a script or notebook for the user's existing client,
context and task, not a new training workflow. SHAP is an external analysis
that makes ordinary prediction calls, not the client's gradient output.

## Establish the question before computing

Reuse the user's data, endpoint or in-process client, model and selected rows.
Ask only for missing choices that change the answer:

- Which numerical output: one named class probability for classification, or
  `prediction` for regression? Never explain a class label or assume a class's
  position. A probability is not a log-odds score.
- Which fixed labelled context? Keep query labels out of the request, and keep
  the context fixed across every masked call. Do not rerun sampling per call.
- Which background population should the prediction be compared with? Select a
  small representative sample from appropriate feature rows, without the target
  or identifier. Do not use held-out outcomes to choose it.
- Which rows and how many evaluations? Start with a few rows and a small
  background. Explain that SHAP runs additional inference, estimate the work,
  and get approval before executing unless the user already authorized this
  bounded analysis. Generating code alone authorizes no calls or deployment.

Record the model/release, client version, feature names and types, context and
background selection, selected output, seed, query rows, and evaluation budget.
A changed context is a different prediction problem, not just a new explanation.

## Choose the interface, not just the explainer name

Use the existing `SDMClient` with either a URL or `SDMClient.in_process()`.
The latter loads actual model weights; it is not a mock and has its own
[installation requirements](in-process.md). Do not silently switch execution
modes or send local data to a remote endpoint.

`sdm.explain.ShapleyExplainer`, `sdm.explain.RecontextualizedShapleyExplainer`,
`sdm.explain.to_shap`, and `sdm.TableTensor` belong to the separate local `sdm`
library. They are not methods or types exported by `sdm_client`. A notebook
using them does not validate a client workflow or establish released support.

For this client, wrap predictions with the optional open source `shap` package.
Install `shap` and `matplotlib` in the user's environment; they are not client
extras. This approach needs ordinary predictions, not `explanation` or
`EXPLAIN PREDICT`, and it works independently of whether the model serves
native gradients. If the user wants gradients or column cohorts instead,
return to the explanation section in [the skill](../SKILL.md).

## Generate the prediction wrapper

Write a complete wrapper and SHAP invocation in the requested script. Keep
these steps together, inside the lifetime of the open client:

1. Save a fixed ordered `feature_names` list. Prepare background and query
   together with `masking_inputs` below. Declare categorical columns from the
   original schema, including numerical identifiers such as categorical ZIP
   codes. Encode string categories before masking: `Independent` does not
   accept raw strings. Decode masked arrays back to original category values
   before scoring. Keep numerical values in a shared float64 representation,
   not the background's integer dtype, which can truncate fractional queries.
   This helper rejects missing values, dates, and integers outside its exact
   range rather than silently converting them. Extend and test those cases
   before using it for other data.
2. Decode each masked array to `to_score`. Build
   `Request(context=context, predict=to_score, target=target, task=task,
   schema=original_schema, entity_table=entity_table)` for every masked batch
   when the caller supplied a schema. Preserve the original entity-table name
   and semantic types; inferring a replacement loses categorical overrides on
   numerical columns. Omit `schema` only when none was supplied. The prediction
   frame must omit the target. The context must not contain the held-out query
   rows with answers.
3. Call `client.predict(request, model=KumoTabular(), outputs=['probabilities'])`
   for classification, or request `['prediction']` for regression. Keep model
   and inference settings the same as for the original score.
4. Convert the result with `to_pandas()`. Select `probability_` followed by the
   actual class label, such as `probability_malignant`, or `prediction` for
   regression. Use the helper below to match every answer by `row_index` and
   return a finite one-dimensional float array in input order. Fail on missing
   or duplicate results, rather than plotting explanations of mismatched rows.
5. Use `shap.maskers.Independent(mask_background,
   max_samples=len(mask_background))` on the encoded background returned by
   the helper, then
   `shap.Explainer(wrapper, masker, algorithm='permutation', seed=42)`.
   With `p` features, start with a budget such as `max_evals=4 * (2 * p + 1)`
   per query row. This is an approximation budget, not proof of convergence.
6. Call the explainer on `mask_rows`, not the original raw frame, while the
   client is still open. Decode its input inside the wrapper. Keep the resulting
   `shap.Explanation` for plots and checks. Supply the original feature names;
   category codes are labels, not numerical magnitudes. For plots, show decoded
   categories as display data and do not interpret a code's color as an ordered
   measurement.

A SHAP `batch_size` is not a cap on endpoint query rows. Multiple background
rows can expand each batch, and some masking paths combine all masks into
one wrapper call. Check the deployment's limits. If necessary, split the
wrapper's frame into requests within those limits, align each chunk's local
`row_index`, and concatenate the arrays in original input order. Do not count
`max_evals` as the number of HTTP calls. Record actual calls and scored rows.
This stateless recipe resends context each time; do not silently create a
session or call `fit()` as though it trains an explanation model.

The following helpers prepare matching masking arrays and align an already
returned DataFrame. Neither makes predictions or claims model output.
Call `masking_inputs(background, rows, categorical_columns)` once, keeping
`mask_background`, `mask_rows`, and `decode` for the wrapper. Encoding is shared
across both inputs, so a query-only category keeps its identity. The context
remains unencoded. Float64 exactly represents integers through `2**53`; larger
integers need another explicitly tested representation, even if categorical.
No raw category values or high-precision integers are silently rounded:

```python
import numpy as np
import pandas as pd


def masking_inputs(background, rows, categorical_columns):
    names = background.columns.tolist()
    if names != rows.columns.tolist() or not names:
        raise ValueError('Expected identical, nonempty feature columns')
    if not set(categorical_columns) <= set(names):
        raise ValueError('Unknown categorical column')
    for source in (background, rows):
        for name in names:
            column = source[name]
            values = (column.cat.categories
                      if isinstance(column.dtype, pd.CategoricalDtype) else column)
            if pd.api.types.is_integer_dtype(values.dtype):
                if any(abs(int(value)) > 2**53 for value in values.dropna()):
                    raise ValueError('Integer exceeds exact float64 range')
    combined = pd.concat([background, rows], ignore_index=True)
    if len(background) == 0 or combined.isna().any().any():
        raise ValueError('Expected nonempty background and no missing values')
    encoded = combined.copy()
    categories = {}
    for name in names:
        column = combined[name]
        if pd.api.types.is_integer_dtype(column.dtype):
            if any(abs(int(value)) > 2**53 for value in column):
                raise ValueError('Integer exceeds exact float64 range')
        if name in categorical_columns:
            codes, labels = pd.factorize(column, sort=False)
            categories[name] = labels
            encoded[name] = codes.astype(float)
        elif pd.api.types.is_numeric_dtype(column.dtype):
            if pd.api.types.is_complex_dtype(column.dtype):
                raise ValueError('Complex features need an explicit encoding')
            encoded[name] = column.astype(float)
        else:
            raise ValueError('Declare categories or explicitly encode dates')
    values = encoded.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite masking input')

    def decode(masked):
        frame = pd.DataFrame(masked, columns=names).reset_index(drop=True)
        for name, labels in categories.items():
            codes = frame[name].to_numpy(dtype=float)
            if (not np.isfinite(codes).all()
                    or not (codes == np.floor(codes)).all()
                    or (codes < 0).any() or (codes >= len(labels)).any()):
                raise ValueError('Invalid masked category code')
            frame[name] = labels.take(codes.astype(int)).to_numpy()
            frame[name] = frame[name].astype(combined[name].dtype)
        return frame

    split = len(background)
    return values[:split], values[split:], decode


def aligned_output(answers: pd.DataFrame, n_rows: int, output: str) -> np.ndarray:
    expected = pd.Index(range(n_rows), name='row_index')
    indexed = answers.set_index('row_index')
    if not indexed.index.is_unique:
        raise ValueError('Duplicate row_index in prediction results')
    if len(indexed) != n_rows or not expected.isin(indexed.index).all():
        raise ValueError('Expected exactly one prediction per input row')
    values = indexed.reindex(expected)[output].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Missing or non-finite prediction output')
    return values
```

## Questions, checks, and permissible conclusions

### Why did this row get this score?

- Check that repeated unmasked predictions with the same context agree within
  a stated numerical tolerance before spending the full budget. If not, stop
  and investigate inference randomness, batch dependence or changed settings.
- Generate `shap.plots.waterfall(explanations[0])`. Report the selected output,
  original prediction, base value and signed contributions.
- Check that `base_values + values.sum(axis=1)` reconstructs the corresponding
  original predictions with `np.testing.assert_allclose`, stating `rtol` and
  `atol` before looking. Check finite values and matching row/feature shapes
  separately. A failed check blocks the explanation; do not fix it by changing
  the displayed base value or loosening tolerance after seeing the residual.
- The base value is the mean selected output over the background under the
  fixed context. It is not automatically the class prevalence or the output
  at a row of feature means. For a probability, `+0.10` is ten percentage points.
- You can say which inputs move this model output relative to this reference.
  You cannot call the contributions causes, recourse, or the reason for the
  observed diagnosis/outcome.

### Which features matter across these rows?

- Generate `shap.plots.beeswarm(explanations)` and rank
  `np.abs(explanations.values).mean(axis=0)` with the original feature names.
- Report the explained population and count. A few demonstration rows do not
  establish a population-wide ranking. A mean absolute value hides direction;
  do not say a globally important feature always raises the prediction.
- Write a stability rule before comparing a second seed or larger budget:
  for example, whether a named leading feature remains in the top three.
  State disagreement as instability, not evidence for a chosen narrative.
- You can describe contributions across this sample, for this output and
  context. You cannot infer improved predictive performance or that a feature
  with small attribution can be removed without loss. Correlated features can
  share credit. Feature removal with a new context answers another question.

### Why did changing the background change the explanation?

- Keep context, query rows, selected output and inference settings fixed.
  Compare background populations deliberately, naming both references.
- Check reconstruction under each background. Different base values and
  contribution signs can be valid even when the original prediction is the
  same. Masking can create unrealistic combinations of correlated features.
- You can explain a difference relative to each reference. You cannot choose
  whichever background produces the preferred story or directly compare these
  numbers with the local library's default mean/mode baseline as if identical.

### Does this prove what a business should change?

No. State the business question separately from the explained model output.
An attribution to a feature is not the effect of changing it in reality.
A deployment intervention needs evidence beyond SHAP. Do not convert a large
contribution into a medical recommendation, causal claim or guaranteed action.

## Return the analysis and its validation status

Return the question, fixed setup and selected output, the script, work estimate
and authorization status, the plots and checks if executed, and two short
statements: **You can say** and **You cannot say**. Include failure or instability
rather than just successful plots. Do not retrain to answer an explanation
request, alter source tables, or expand into a ranking/relational explanation;
load [the relational skill](../../sdm-relational/SKILL.md) for those questions.

Distinguish code/syntax checks, tests with simulated outputs, actual in-process
model execution, and a live NIM run. A simulated endpoint is not live validation;
plot creation and additivity do not prove the model is accurate. If access or
hardware blocks a run, report it without inventing results or a verified output
block. Never bypass TLS or SSH host verification to obtain a test endpoint.

See the [SHAP API reference](https://shap.readthedocs.io/en/latest/api.html)
for the explainer, masker and plotting contracts.
