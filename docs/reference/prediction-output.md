# Prediction output

`predict()` always returns a `PredictionResult`, not a DataFrame or an
explanation.

```python
result = client.predict(request, model=KumoRelational())
result.to_pandas()  # always a frame
result.explanations.gradients  # empty unless the model returned structured gradients
result.metadata  # what the endpoint reported, and on the relational model the query
```

## The query a result answered

A result of a predictive query on the relational model says what it answered, under `result.metadata['query']`:

```python
result.metadata['query']
# {'text': "PREDICT SUM(Sales.Amount WHERE Sales.Channel = 'web', 0, 30, days) FOR EACH Customers.CustomerKey WHERE Customers.Segment = 'a'",
#  'entity': 'Customers.CustomerKey',
#  'filters': ["Customers.Segment = 'a'", "Sales.Channel = 'web'"],
#  'window': [{'start': 0, 'end': 30, 'unit': 'days'}],
#  'on': ['Sales.SaleDate'],
#  'anchor_time': '2024-04-29T00:00:00'}
```

`filters` lists the entity filter and each aggregation's filter.
`window` and `on` give each aggregation's window and the date it counts by.
`anchor_time` is the time the predictions are made at.
Java reads the same under `query` in `result.metadata()`.

## How many rows come back

The shape depends on the **task**, not the model.

| Task | Rows |
|---|---|
| classification | one per entity |
| multiclass classification | one per entity, with a probability per class **as columns** |
| regression | one per entity |
| ranking | one per entity, the `k` candidates **in a list** |
| forecasting | one per entity per step |

Ranking is the exception to the row-per-answer rule: expanding the candidates
would make `row_index` no longer identify a row, so they arrive under
`rankings`, and under `prediction` when that is asked for, as a list per
entity. Three entities ranked `TOP 3` come back as three rows, not nine.

## Predict sales and units for the same promotions

One paid order for three items at $20 each adds $60 to sales and three to
units sold. Counting orders would give one. Use a separate sum for each
measure, with the same promotions, filter and dates.

```text
PREDICT SUM(Sales.amount WHERE Sales.status = 'Paid', 0, 1, months)
FOR EACH Promotions.id
```

```text
PREDICT SUM(Sales.units WHERE Sales.status = 'Paid', 0, 1, months)
FOR EACH Promotions.id
```

In this example, `Sales.promotion_id` links to `Promotions.id`. Amounts are
in US dollars. The time column `Sales.month` labels each month with its first
day at midnight UTC. June has closed, so both queries predict July.

Run the [example](../../examples/local/promotion_forecast.py) from the
repository root with a connected client and a stable snapshot of the data.

```python
from examples.local.promotion_forecast import promotion_forecast

rows = promotion_forecast(
    client, schema, [7, 8],
    last_closed_month='2026-06-01',
    data_coverage={'Sales': [['2024-10-01', '2026-07-01']]},
)
```

The example builds and checks both requests before sending either. When
the promotions fit in one batch, two valid measures take two model calls.
Each row identifies the promotion, month, measure and unit. Match by ID
within the checked month, even if the replies arrive in different orders.

If a prediction is missing, its value stays blank and `error` explains why.
A predicted zero stays zero. If the SDK rejects a request or an incomplete
response, the error applies to that measure. The other measure can still
succeed.

## A ranking can hold fewer than k candidates

A ranking is asked as one yes-or-no question per candidate: will this entity link to it in the window?
Each question learns from a sampled context of other entities, and if none of them linked to a candidate in the window, that context holds one answer only.
The endpoint refuses such a question, so the client leaves that candidate out rather than refusing the whole ranking.
No call is sent for it, and it gets no score: it is in no row's `prediction` or `rankings`.

The result names the candidates it left out, in the order you passed them:

```python
result = client.predict(request, model=KumoRelational())
result.unscored_candidates  # (13, 14), or () when every candidate was scored
```

Each row then ranks only the scored candidates, so it can hold fewer than `k`.
The client warns once, naming the candidates it left out.
A candidate's context is shared by every entity in the ranking, so a candidate left out for one entity is left out for all.
If every candidate is left out there is nothing to rank, and `predict()` raises `UnsupportedRequestError` before sending anything.

A larger `num_context_samples` can reach entities that did link to a candidate.
On sparse data, such as a catalogue where most products sell rarely, it often can't.

**Recommended pattern: rank over a table of pairs.**
When you can provide a table, or a view, with one row per (entity, candidate) pair, ask one classification over the pairs instead.
Each pair is scored from the features of its entity and its candidate, and the context pools every pair, so a candidate nobody linked to recently is still scored.
It is one call rather than one per candidate.
The events table needs a `pair_id` column linking each event to its pair.
The pairs table should hold the pairs you want scored, plus enough other pairs, some that linked and some that didn't, for the context to learn from.

```python
schema = Schema.from_source(
    source,
    primary_keys={
        'customers': 'customer_id',
        'products': 'product_id',
        'orders': 'order_id',
        'pairs': 'pair_id',
    },
    time_columns={'orders': 'ordered_at'},
    relationships=[
        Relationship('orders', 'pair_id', 'pairs', 'pair_id'),
        Relationship('pairs', 'customer_id', 'customers', 'customer_id'),
        Relationship('pairs', 'product_id', 'products', 'product_id'),
    ],
)
# Here a pair_id is '<customer_id>_<product_id>'; rank customer 42's candidates.
request = PredictiveQuery(
    'PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH pairs.pair_id',
    schema,
).materialize(indices=[f'42_{product}' for product in candidates])
scores = client.predict(request, model=KumoRelational()).to_pandas()
ranking = scores.sort_values('probability_True', ascending=False)
```

## What a regression reports

The relational model predicts a distribution for a regression, and `prediction` is its median.
That matches what the engine returns.
Pass `materialize(..., prediction_statistic='mean')` for the mean instead.

Choose `'mean'` when predictions will be added up across entities, such as total demand over products.
Means add up and medians don't, so on a right-skewed target the sum of the medians understates the total.
The mean is approximate: the NIM averages the model's 999 predicted quantiles, which trims the tails.
On a zero-inflated target neither statistic is pinned to 0, and both can land slightly below it, because the predicted quantiles are not clipped to the target's range.

A regression on the tabular model reports the mean, that model's default, and doesn't take `prediction_statistic`.

## Joining

Every row carries `row_index`. It also carries the entity `id` when the model
has one; a single-table request may have none.

**Join on the key when it is there, otherwise on `row_index`. Never on row
order.** The endpoint is not required to return rows in the order they were
sent, and a request split across several calls certainly will not.

`row_index` is the *position* in the frame passed as `predict`, not that
frame's index label, so drop the index before making it a column. A frame that
was filtered or sorted carries labels that are no longer its positions, and
merging on those pairs a row with another row's answer, or drops it, without
saying so.

```python
answers = result.to_pandas()
joined = (
    to_score.reset_index(drop=True)
    .reset_index(names='row_index')
    .merge(answers, on='row_index')
)
```

## Columns

| Field | Column(s) |
|---|---|
| `prediction` | `prediction` |
| `probabilities` | `probability_<class>`, one per class |
| `quantiles` | `quantile_<level>`, one per level |
| `scores`, `embeddings` | one column holding a list |
| `rankings` | one column holding a list of dicts |

## Reading an explanation

Request `outputs=["prediction", "explanation"]` or prefix PQL with `EXPLAIN PREDICT`.
For a model that returns `sdm_gradient_v1`, `result.explanations.gradients` maps each prediction to its validated gradients; `result.explanations.gradients.to_pandas()` gives one row per gradient.
Java exposes `result.explanations().gradients().entries()` and `toArrow(allocator)`; callers close the returned Arrow root before closing their allocator.

Keys are entity IDs when they identify rows uniquely, otherwise `row_index`; forecasts add the forecast step to each key.

| Prediction rows | Explanation key |
|---|---|
| Unique entity IDs | `id` |
| Missing or repeated IDs | `row_index` |
| Forecast | `(id, forecast_step)`, or `(row_index, forecast_step)` when needed |
Merging results preserves every explanation, including repeated IDs and repeated merges.
For explained results, unambiguous row indices are preserved; collisions across parts receive consistent new indices in both the predictions and explanations, without changing input results.
Related rows and hop distances refer to the exact sampled request, without additional warehouse reads.
Gradient columns describe the model's **preprocessed numerical features**, including derived datetime features; they are not causal effects or general feature importance.
Java Arrow views retain ordinary string/integer key types; mixed or wider keys use lossless JSON text with explicit schema metadata.

`EXPLAIN` changes requested outputs, not a fitted session's question identity.
The endpoint must support gradients; client-assembled candidate rankings remain unsupported.
An explicitly empty `outputs=[]` is invalid even with `EXPLAIN`.
There is no separate client explanation row/context limit; deployment limits still apply.
Unknown explanation formats remain available through the raw accessors below.

### Entry contents

Each entry has `outputs`, naming the explained scores in order.
Tabular entries contain `instance`, with `columns` and `gradients[output][column]`.
Relational entries contain `related`, mapping table names to `rows`, `columns` and `gradients[output][row][column]`.
Related rows contain the values sent to the model; meaningful source keys appear in `keys`, while generated transport keys stay hidden.
The entity's own table is included; the synthetic question row is not.
For a prediction per group, the entity's own row is the group's row, which carries each grouping value in a column `__kumo_group_<column>`.
Context examples receive no gradients.
A sampled row reached through multiple paths has one gradient per output/column, not one per path.

The flat view includes `table`, `hop`, `key`, `row`, `output`, `column` and `gradient`, alongside the prediction identity.
`hop` is zero for the entity's own row and absent for an unreachable related row.
`output` matches the prediction frame's column spelling, such as `probability_yes` or `quantile_0.1`.

### Constructing results in Python

`PredictionResult(..., explanations=mapping)` also accepts manually supplied per-row entries.
Merging validates their association with the prediction rows in Rust and refuses entries that cannot be matched.
Repeated IDs and forecast steps remain distinct through result merging.
Java retains its existing result-construction visibility; results produced by Java calls use the same Rust identity rules.

### Raw explanations and other formats

`result.explanation` remains the raw endpoint payload.
`result.explanation_view` provides an immutable snapshot of that payload, or `None` when there is no explanation.
The view exposes `raw`, nested `details`, `summary`, `warnings`, `cohorts` and `subgraphs`.
Missing fields are `None`; malformed requested fields raise `StructuredDataError` with code `INVALID_REQUEST` and a field path.
Unknown fields remain available through `raw`.

```python
view = result.explanation_view
if view is not None:
    view.print()
    importance = view.feature_importance(normalize=True)
    if importance is not None:
        print(importance.to_pandas())
```

Feature importance is available for `kumo_rfm_v2_1` subgraph cell attribution.
It sums signed scores by table and column, skipping missing/null scores and rejecting nonnumeric or nonfinite scores.
Normalization divides aggregated scores by their total absolute magnitude: `-2, 6` becomes `-0.25, 0.75`.
Zero totals remain zero.
An absent or unsupported attribution returns `None`, while an explicitly empty attribution returns an empty report.
The view reads no prediction rows and makes no warehouse, model or summary-generation calls.
Only an explicit feature-importance request invokes local Rust numerical processing.

Java offers `result.explanationView()`, nullable accessors with the same meaning, `toText()` and `featureImportance(boolean normalize)` returning immutable records.
Python text, print and pandas views are local presentation helpers.

## Schema metadata reports

`schema.metadata_report()` and `schema.link_report()` snapshot the schema's existing table descriptors and directed relationships.
Individual tables expose `table.metadata_report()`.
Reports provide immutable records, `to_text()`, `to_pandas()` and `print()`; `schema.print_metadata()` and `schema.print_links()` are shortcuts.
They do not read source rows, infer new metadata or change the schema.
Java provides corresponding `metadataReport()`, `linkReport()` and `toText()` methods with immutable records.

The metadata report says where each type and key came from.
Here `Schema.from_data` inferred everything, then `schema['Sales']['Channel'].stype = 'categorical'` declared one type:

```text
Sales
  SaleKey: int64, ID, type inferred (primary key, inferred)
  CustomerKey: int64, ID, type inferred
  Amount: float64, numerical, type inferred
  Channel: string, categorical, type declared
  SaleDate: timestamp[us], timestamp, type inferred (time column)
```

`type declared` means you set the semantic type; `type inferred` means the client chose it.
A key marked `inferred` is one the client picked, rather than you or the source's own primary key.
`to_pandas()` holds the same in the columns `stype_inferred` and `primary_key_inferred`.
A schema built by hand, `Schema(tables, relationships)`, records no origin: `stype_inferred` is `None`, and the text names none.
Java reads them as `ColumnMetadata.stypeInferred()` and `TableMetadata.primaryKeyInferred()`.

### Context column associations

When explanation output is requested, `result.explanations.columns` describes how context feature cohorts relate to observed targets.
These are associations, not causal effects or model gradients.
Use `.to_pandas()` in Python, or `result.explanations().columns().toArrow(allocator)` in Java.
Java callers close the Arrow root before its allocator.
The table contains table, hop, column, semantic type, cohort, class, share and mean, one line per cohort and class, columns in context order.
It describes the labelled rows the request sends; rows the leak check removed are not in it, and a request sent as several calls counts each row once.
A numeric cohort's edges print with as many decimals, from two to six, as keep adjacent edges apart.
A categorical column with more than ten cohorts merges the rarest into `OTHER(*)` and keeps missing values as `N/A`.
An empty labelled context produces an empty table; unsupported tasks or unavailable statistics produce no column analysis and a warning, while prediction remains usable.
Fitted models analyze the context after holdout and reuse it, including when EXPLAIN is requested only on a later prediction.
Merging results with different analyses requires an explicit `columns=` override (the corresponding Java overload), so an unrelated request's analysis is never silently chosen.
