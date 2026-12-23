---
name: sdm-tabular
description: "Ask kumo-tabular a question about rows of one table: classification or regression over labelled rows and rows to score, with no relationships and no time windows. Triggers: kumo-tabular, KumoTabular, single table prediction, tabular classification, tabular regression, score these rows, Request(context=, predict=), PredictiveQuery on one table, SDMClient.in_process, run the model in this process, no NIM, SHAP, Shapley values, waterfall plot, beeswarm, feature contributions."
---

# Asking kumo-tabular

One table. You hold rows whose answer is known and rows whose answer you want.
Both go in one request, the model reads them together, and the answer comes
back a row at a time.

Load [`../sdm-relational/SKILL.md`](../sdm-relational/SKILL.md) instead when the
question is about an entity and the records linked to it. The two models share
this client's objects -- `Schema`, `PredictiveQuery`, `Request` -- and the
language. What differs is almost everything that can be asked in it.

Answer with the code first, then one short line for each fact the answer
turns on: the `task=` it states, the outputs it asks for, the column to join
on, what is refused and why. Say each of those outright.

## What it can be asked

Read it, do not recall it:

```python
from sdm_client import SDMClient, KumoTabular

with SDMClient(url='http://localhost:8000') as client:
    client.capabilities(KumoTabular())  # what this client will send
    client.models()                     # what the endpoint advertises
```

| | `kumo-tabular` |
|---|---|
| Tasks | `classification`, `regression` |
| Outputs | `prediction`, `probabilities`, `quantiles`, `explanation` |
| Several tables | no |
| Relationships | no |
| Explanations | yes |
| Sessions | yes |

Anything outside that list belongs to the relational model. Asking for
`rankings` or a forecast here is refused before a request
is sent.

Outputs narrow again by task, and that narrowing happens at the endpoint rather
than in the client: `probabilities` on a classification, `quantiles` on a
regression, and asking for the wrong one comes back as
`422 UNSUPPORTED_OUTPUT`. `quantiles` gives a column per decile,
`quantile_0.1` through `quantile_0.9`, beside the point prediction.

Gradient-capable models also accept `outputs=['prediction', 'explanation']`
or `EXPLAIN PREDICT`.
Read per-row gradients with `result.explanations.gradients.to_pandas()`; these describe preprocessed numerical features, not causal effects.
Each entry has `outputs` and `instance`, with numerical `columns` and `gradients[output][column]`; there are no related tables.
Keys are unique entity IDs, or `row_index` when IDs are missing or repeated.
The client imposes no separate explanation row limit; the endpoint must support gradients.
The optional Python model runtime also supports them.
`EXPLAIN` adds explanation output without dropping ordinary outputs; `outputs=[]` remains invalid.

```python
# With missing or repeated IDs, keys are row_index values.
entry = result.explanations.gradients[0]   # row_index 0 under that assumption
entry['outputs']                           # the explained scores, in order
entry['instance']['columns']               # the model's preprocessed numerical columns
entry['instance']['gradients']             # [output][column]
result.explanations.gradients.to_pandas()  # one line per (row, output, column)
analysis = result.explanations.columns
if analysis is not None:
    cohorts = analysis.to_pandas()        # one line per (column, cohort, class)
```

Column explanations are on `result.explanations.columns`, which is `None` unless `explanation` was asked for or when statistics are unavailable, so check it before calling `to_pandas()`.
This client computes them from the labelled rows sent with the request; the endpoint does not.
Column explanations group the labelled rows into cohorts by each column, leaving out the key, the target, and timestamps.
`share` is the fraction of the population included in that column analysis that belongs to the cohort; `share: 0.2` means 20%.
Missing numerical values are excluded, so this population can differ between columns.
Consider how well each cohort is represented before interpreting differences; a small share does not necessarily mean a small absolute sample size.
For regression, `mean` is the average observed target within the cohort, in the target's units, and `class` is `None`.
For example, for an order total in dollars, `mean: 120` means an average observed total of $120.
For classification, `class` names the target label and `mean` is the proportion of the cohort with that observed label.
For example, `class: "churned"` and `mean: 0.3` means 30% of the cohort's labelled examples churned; it is not an individual prediction's probability.
Compare means within the same column and class.
These are associations in the labelled rows, not gradients and not causes.
A session makes them once, at `fit()`, from the context it pins.

## SHAP and questions about feature contributions

For "which features raised this score?", SHAP values, waterfall or beeswarm
plots, or comparisons across rows, load [the SHAP reference](references/shap.md).
It covers a wrapper around ordinary predictions, explicit background and output
choices, row alignment, budget approval, reconstruction and stability checks,
and what the analysis does and does not let a stakeholder claim.

Native gradients describe local sensitivity, not additive SHAP contributions.
Neither gradients nor labelled-context cohorts substitute for SHAP. The local
`sdm.explain` notebook APIs are not client APIs. Do not start training or assume
native explanation support is required for the external SHAP workflow.

## The whole interface

```python
import pandas as pd
from sdm_client import Request, SDMClient, KumoTabular

labelled = pd.DataFrame(
    {
        'age': [31.0, 44.5, 28.0, 51.0, 39.0],
        'spend': [120.0, 430.0, 90.0, 510.0, 260.0],
        'churn': [0, 1, 0, 1, 0],
    }
)
to_score = pd.DataFrame({'age': [33.0, 47.0], 'spend': [150.0, 480.0]})

request = Request(
    context=labelled, predict=to_score, target='churn', task='classification'
)

with SDMClient(url='http://localhost:8000') as client:
    answer = client.predict(
        request, model=KumoTabular(), outputs=['prediction', 'probabilities']
    )
print(answer.to_pandas())
```

**Verified** against a live endpoint:

```
   row_index  prediction  probability_0  probability_1
0          0           0       0.850108       0.149892
1          1           1       0.049825       0.950175
```

`row_index` is the position in the frame you passed as `predict`. Join on it.

A probability column is named for the class it belongs to, not numbered by
position, so a target of `'a'`, `'b'` and `'c'` gives `probability_a`,
`probability_b` and `probability_c`. Read the class out of the column name
rather than assuming an order.

## Without a NIM

Every example here points at a NIM. With none to point at, the same client
runs the model in this process: `SDMClient.in_process()` in place of the URL,
and the rest unchanged. It is an extra, it loads the published weights, and on
a CPU its numbers differ from a GPU's, sometimes by a tenth or more of a
probability. So score every row you compare on one device, and set a threshold
from scores made on the device that will apply it. All of that is in
[`references/in-process.md`](references/in-process.md).

## Choosing the task

`task=` is yours to state, and it is worth stating. A target holding two whole
numbers is read as a classification, which is usually right and sometimes not:
a count of 0 and 1 visits is a quantity, not a label. The client warns when it
guesses that way and names the argument that settles it.

- `task='classification'` for a label, however it is spelled: `0`/`1`,
  `'churned'`/`'stayed'`, more than two classes.
- `task='regression'` for a quantity.

A regression that wants a range rather than a point asks for
`outputs=['prediction', 'quantiles']`, and gets `quantile_0.1` through
`quantile_0.9` beside the prediction. `probabilities` is for a
classification: on a regression it is `422 UNSUPPORTED_OUTPUT`.

## Which rows get scored

`Request(context=..., predict=...)` takes two frames and sends exactly those
rows. It trims neither, and holds the context to no size of its own: a
context larger than the endpoint takes is the endpoint's refusal.

The rows to score need not appear in the labelled half, and usually should not:
they are the rows whose answer you do not have.

To score rows of a frame you already hold, naming them by key, ask a predictive
query instead. The same frame then supplies both halves: the rows you name are
scored, the rest become context.

```python
from sdm_client import PredictiveQuery, Schema

customers = pd.DataFrame(
    {
        'customer_id': range(20),
        'age': [30.0 + i for i in range(20)],
        'spend': [100.0 + 20 * i for i in range(20)],
        'churn': [i % 2 for i in range(20)],
    }
)
schema = Schema.from_data(
    {'customers': customers}, primary_keys={'customers': 'customer_id'}
)
request = PredictiveQuery(
    'PREDICT customers.churn FOR EACH customers.customer_id', schema
).materialize(indices=[7, 12, 3], model=KumoTabular())

with SDMClient(url='http://localhost:8000') as client:
    answer = client.predict(
        request, model=KumoTabular(), outputs=['prediction', 'probabilities']
    )
print(request.context_rows, 'rows of context')
print(answer.to_pandas())
```

**Verified** against a live endpoint:

```
17 rows of context
   row_index  id  prediction  probability_0  probability_1
0          0   7           0       0.664439       0.335561
1          1  12           1       0.242538       0.757462
2          2   3           0       0.751313       0.248687
```

Twenty rows in, three named, and `request.context_rows` is 17: the scored rows
are held out of their own context. `materialize()` also samples the context
to 10,000 rows unless you pass `num_context_samples`.

On this model the language is cut down to a column of one table as the target:
no aggregation, no window, no comparison, no forecast, no ranking, no entity
filter. A schema with a second table is refused and names the model that can
answer it. [`references/pql.md`](references/pql.md) is the whole of it, with
each refusal quoted.

## Asking the same context more than once

A fitted context can be held open and asked repeatedly, which is worth doing
when the labelled half is large and the rows to score arrive in batches:

```python
first_rows = Request(
    context=labelled, predict=to_score, target='churn', task='classification'
)
more_rows = Request(
    context=labelled,
    predict=pd.DataFrame({'age': [25.0, 60.0], 'spend': [80.0, 600.0]}),
    target='churn',
    task='classification',
)

with SDMClient(url='http://localhost:8000') as client:
    fitted = client.fit(first_rows, model=KumoTabular())
    first = fitted.predict(first_rows)
    second = fitted.predict(more_rows)
    fitted.close()
print(second.to_pandas())
```

**Verified** against a live endpoint:

```
   row_index  prediction  probability_0  probability_1
0          0           0       0.998261       0.001739
1          1           1       0.018095       0.981905
```

`predict()` on a fitted model takes a `Request`, not a bare frame, and the
pinned context is the one it answers from. `fit()` is the only way to build
one: `FittedModel(...)` raises and names `fit()`.

A session pins the context into one process's memory on the endpoint, so a
deployment behind several replicas needs requests for one session to reach the
same one. `fit()` is answered by whichever replica takes it, so turn on
sticky sessions (cookie or client affinity) on the load balancer, or run one
replica. A call that reaches a replica without the session is refused, since
that replica holds no such session: fit again, and check the affinity.
`fitted.session_id` is the id to look for in the endpoint's logs.

In short, for batches against one context:

1. `fitted = client.fit(request, model=KumoTabular())` once.
2. `fitted.predict(batch)` for each batch, where `batch` is a `Request`.
3. `fitted.close()` when done; closing the client closes it too.
4. Sticky sessions, or one replica, behind a load balancer.

## How well it answers

`PredictiveQuery.accuracy_report(client, model=KumoTabular(), held_back=5)`
holds back labelled rows, predicts them with their answers hidden, and
compares. A class is scored by the share predicted right, and a number by the
mean absolute error. Some labelled rows must stay as context: holding back
every one is refused, and the refusal says how many fewer to hold back.

## When it refuses

Every refusal is a `StructuredDataError` or one of its subclasses, and each
names what to change.

| Refusal | Cause |
|---|---|
| a task the model does not serve | `forecasting` and the rest are relational; no released model serves `temporal_link_prediction` |
| an output it does not produce | `rankings`, `embeddings`, `scores` |
| relationships | this model reads one table; use `kumo-relational` |

Catch `StructuredDataError` to catch all of them.

## Then

- [`references/pql.md`](references/pql.md) — the query language on one table
- [`references/in-process.md`](references/in-process.md) — the model in this process, with no NIM
- [`../sdm-relational/SKILL.md`](../sdm-relational/SKILL.md) — when the question is about an entity and what it links to
