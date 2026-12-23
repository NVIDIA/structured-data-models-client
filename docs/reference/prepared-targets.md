<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prepare numeric targets

Some targets need a data-preparation step before schema creation. The runnable
[examples](../../examples/local/prepared_targets.py) leave the SDK's numeric and
relationship rules unchanged. Run them from the repository root.

For stable row IDs, historical regions, shipment dates and list expansion,
see [Prepare event history](prepared-event-history.md).

## Durations

Choose a unit and put it in the column name. Two hours becomes
`DurationSeconds = 7200`. For values already stored as timedeltas:

```python
events['DurationSeconds'] = duration_seconds(events['Duration'])
events = events.drop(columns=['Duration'])
```

Parse numeric input with its known unit, for example
`pd.to_timedelta(values, unit='ms')` for milliseconds. Do not infer a unit from
the values' size. Missing values remain missing, and negative or fractional
durations remain signed numbers. A calendar month has no fixed number of
seconds. Choose a reference date and a calendar rule before converting it.

## Keep future answers out of training

For a March 1, 2024 prediction, a February 20 example asking for the next
30 days includes March 8. Its answer cannot be known until March 21 at the
earliest. An older example whose window closed in January but whose answer
arrived March 2 is also unavailable on March 1.

For a PQL target such as `SUM(Orders.Amount, 0, 30, days)`, keep Orders
and set its time column to the order timestamp if orders were known then.
The same table supplies earlier history and later training answers. Keep
evaluation results, split flags and copies of the answer out of model
features, including on linked tables. For a column target, pass all scoring
IDs in `indices` and choose training IDs with `context_indices` before batching.

For answers you supply yourself, `schema.materialize_examples` uses the
training rows you give it. It cannot infer when a supplied target became
known. Run the [preparation helper](../../examples/local/prepared_targets.py)
on the entire scoring list before making requests.

- Use matching integer or text `ENTITY` keys and parsed `ANCHOR_TIMESTAMP`
  values in both tables. Use UTC or timezone-aware timestamps.
- In the training table, supply one row for each published version of an
  answer. `WINDOW_END` is the actual end of the future outcome period.
  `KNOWN_AT` is when that version of the complete answer first became available.
- Each prediction date uses the latest version known by then. A version with a
  missing `TARGET` withdraws the earlier answer at `KNOWN_AT`, even when
  the withdrawal has no `WINDOW_END`. Two versions of one answer with the
  same `KNOWN_AT` are refused.
- Keep only complete rows with `ANCHOR_TIMESTAMP < WINDOW_END <= KNOWN_AT`.
  For each prediction date, the helper uses answers known by that instant,
  including an answer published exactly then. A missing answer stays out.
  Zero is a valid answer.

```python
from examples.local.prepared_targets import examples_by_cutoff
from sdm_client import RelationalTask

task = RelationalTask('regression', 'Customers')
features = schema.without_table('Results')
for training, scoring in examples_by_cutoff(answers, requested):
    request = features.materialize_examples(task, training, scoring)
    # Use scoring.index to put results back in the original request order.
```

Here Results holds evaluation data. Prefer leaving it out when building
the schema. The helper excludes every requested entity and date pair from
all training batches, even for a later prediction. Other dates for that
entity remain eligible. Predictions contain only IDs and dates. If any
cutoff has no usable answers, preparation stops before yielding any requests.

## Totals for promotions

Use `Schema.static_range_labels` to calculate historical outcomes directly.
Both Promotions and Sales need stable primary keys. Product keys identify
matching sales, and each SaleKey counts once per promotion. Two distinct sales
with the same amount both count. No target column or range relationship is added.

```python
from sdm_client import RelationalTask, StaticRangeTarget

target = StaticRangeTarget(
    entity_table='Promotions', event_table='Sales',
    amount_column='Amount', entity_product_key='ProductKey',
    event_product_key='ProductKey', event_time_column='PurchasedAt',
    start_column='StartDate', end_column='EndDate',
    bounds='both', overlap='each', timezone='America/Los_Angeles',
    observed_start=pd.Timestamp('2024-01-01', tz='America/Los_Angeles'),
    observed_end=pd.Timestamp('2024-03-31 23:59:59', tz='America/Los_Angeles'),
)
context = schema.static_range_labels(target)
request = schema.materialize_examples(
    RelationalTask('regression', 'Promotions'), context, prediction_examples,
)
```

`bounds` explicitly selects included endpoints: `both`, `left`, `right` or
`neither`. A DATE includes its whole calendar day, so March 1–7 includes
23:59 on March 7 and excludes midnight on March 8. A TIMESTAMP denotes an
exact instant. `timezone` interprets dates and timestamps without an offset.
Ambiguous or nonexistent local times fail instead of being guessed.
For a non-UTC timezone, event timestamps must carry explicit offsets or a named
zone. Normalize them before loading if necessary. A local timestamp without
an offset could otherwise disagree with the SDK's feature cutoff and is refused.
Period DATE columns may remain unzoned when the events carry their zone.
When a Source stores event timestamps as offset-bearing text, set an explicit
`timestamp_format`, for example
`schema['Sales']['PurchasedAt'].timestamp_format = '%Y-%m-%dT%H:%M:%S%:z'`,
or expose parsed timezone-aware timestamps. This gives label calculation and
model-input cutoffs the same clock; unformatted offset-text event clocks on
Sources are refused. Explicit formats also apply to text period bounds:
`'%d/%m/%Y'` denotes calendar dates, including the whole final day.

`overlap='each'` credits a sale once to each matching promotion.
`overlap='reject'` refuses overlapping periods for the same product.
The observed bounds confirm complete event history. Completed periods with
no matching sales yield zero. Incomplete periods or matching sales with
missing amounts are reported and excluded from training.

The output has `ENTITY`, `ANCHOR_TIMESTAMP` and `TARGET` columns. Each anchor
is just before the first included outcome, so a sale exactly at the start
cannot also be an input. Prediction examples supply the same entity and
anchor columns without TARGET. Entity availability must reflect when the
promotion's features became known, before the anchor. Do not configure its
future period start as its availability date. Keep sales timed by their event
date and omit realized totals from input features.

If Sales has no rows before any context cutoff, prepare the labels first and
use `schema.without_table('Sales')` for `materialize_examples`. This keeps
promotion and product features while leaving out a related table with no
training history. The hosted relational model can otherwise return an invalid
output tensor for that empty context table, including with SDK 2.0.0.

This is a static task and does not accept a relative PQL window. Reads and
memory are bounded, with a clear refusal rather than partial totals if the
source or request limits are exceeded. Event amounts use the same exact
aggregation and final model precision as ordinary SUM targets.

## Unsupported columns

Drop unused unsupported columns before `Schema.from_data`, for example
`data.drop(columns=['Attachment'])`. For a Source, declare only selected
columns in `SourceTable.columns` before constructing `Schema(..., source=...)`.
This prevents them from entering previews and subsequent row reads.
`exclude_cols_dict` excludes model features later and does not prevent the
initial schema read. Keep columns needed by keys, dates, relationships, targets
or filters. Removing one requires correcting the corresponding configuration
or query.
