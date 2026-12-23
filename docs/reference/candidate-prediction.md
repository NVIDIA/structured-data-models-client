<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Predict over supplied candidates

`SDMClient.predict_candidates` scores one candidate at a time. It keeps one
request payload in memory and retains the scores. Each scorable candidate
still requires a model call. Sampling, historical labels, written paths and
`ON` follow the same rules as ordinary rankings.

## Larger rankings

```python
query = PredictiveQuery(
    'PREDICT LIST_DISTINCT(Sales.ProductKey, 0, 30, days) '
    'RANK TOP 25 FOR EACH Customers.CustomerKey',
    schema,
)
result = client.predict_candidates(
    query,
    indices=customer_ids,
    candidates=product_ids,
    model=KumoRelational(),
    max_candidates=5000,
    time_limit=1800,
)
```

The default is 200 distinct candidates. Increasing `max_candidates` explicitly
permits up to 5,000. The bound is checked before candidate data is read.
Duplicate candidates are scored once. Ranking output retains the best `k`
values and scores, as with ordinary rankings. The ordinary `materialize` method
retains its 200-candidate limit because it holds all candidate payloads.

Runs also accept at most one million supplied entity-candidate combinations.
Split the customer IDs into smaller requests when necessary. Each candidate's
entities must fit one model call, as with ordinary rankings.

The SDK reports the maximum call count before inference. `result.metadata`
contains `candidate_count`, the actual successful `model_calls`, and `complete`.
These count prediction calls. Configured HTTP retries can add attempts.
Merging results sums both counts, including candidates evaluated in multiple
entity batches. `complete` is true only when every part is complete. Mixing
candidate results with ordinary results leaves both counts unknown (`None`
in Python, `null` in Java) and `complete` false.
Five thousand candidates can still be expensive: streaming reduces memory,
not the amount of model computation. Measure a smaller run on the deployment
before committing to a larger budget.

## Multiple labels

For an unranked temporal `LIST_DISTINCT`, supply a threshold.
Products have no date of their own, so the window names the date of the sales
with `ON`:

```python
query = PredictiveQuery(
    'PREDICT LIST_DISTINCT(Products.Category WHERE Sales.Channel="web", '
    '0, 30, days ON Sales.SaleDate) FOR EACH Customers.CustomerKey',
    schema,
)
result = client.predict_candidates(
    query,
    indices=customer_ids,
    candidates=['Books', 'Games', 'Music'],
    threshold=0.5,
    model=KumoRelational(),
)
```

Each candidate asks whether the customer will reach that value in the window.
`prediction` contains values with probability **at least** the threshold, in
candidate input order. It can contain several values or be empty. `rankings`
contains every scored value and its probability, sorted by probability.
For probabilities `0.8`, `0.5`, `0.1`, the example selects Books and Games.
The probabilities are independent binary predictions and need not sum to one.
Select the threshold using historical validation for the application's costs
of missed and incorrect labels. The SDK does not calibrate it automatically.

Candidates without both positive and negative context examples remain in
`unscored_candidates`. They are unknown, not negative predictions. `complete`
is false when any candidates remain unscored. No model call is made for them.
If none can be scored, the call raises. This is finite candidate scoring, not
open-ended set prediction or support for list-valued input cells. Ordinary
unranked `materialize` calls retain their existing refusal.

## Time limits and failures

`time_limit` defaults to 300 seconds and accepts up to one day. The SDK checks
the scoring budget before and after each candidate materialization and model
call, and after result assembly. Queue waits and initial schema preparation
are outside the budget. A candidate materialization may finish several source
reads before the next check. The budget cannot interrupt a blocking source
read or model request, which retains its configured timeout.
A failure or expired budget raises instead of returning a partial prediction.
Keep source data stable for the run, using the source's snapshot or transaction
facilities when it can change concurrently.

## Java

`SdmClient.predictCandidates(query, schema, materializeOptions)` uses the same
defaults. Supply the bounds and optional selection threshold explicitly with:

```java
PredictionResult result = client.predictCandidates(
    query, schema, materializeOptions,
    5000, Duration.ofMinutes(30), null);
```

Set candidates and indices on `MaterializeOptions`. For multiple labels, pass
an unranked temporal query and a threshold such as `0.5` instead of `null`.
Python and Java use the same Rust implementation, including custom Sources.
