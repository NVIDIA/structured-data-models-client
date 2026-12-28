# Limits

The client does not enforce the endpoint's size limits: context rows, rows scored per call, request bytes and tables.
A deployment that raises them is not held back. Requests above an endpoint's configured limits may be refused by that endpoint or its gateway. NIM can return detailed limit advice. Databricks Model Serving preserves structured refusal codes but sanitizes some error text.

## In-process execution and preparation

`SDMClient.in_process()` has no HTTP endpoint enforcing deployment limits. The client retains conservative sampling and batching defaults, but does not impose a fixed maximum row count based on assumed hardware. Explicitly larger requests must fit available host and device memory. SDM's internal chunking does not guarantee that all inputs fit, including the client's earlier sampling and conversion work.

`query.materialize(..., lag_timesteps=3)` requests three historical target-feature columns. Preparation grows with the number of examples and lag columns, before any model call. Choose the history length needed for the task. Input, date-range and overflow validation remain in place, without a separate fixed lag-memory budget.

In a forecast, lag *k* of step *s* is the one period that ends *k* × *s* periods before the prediction date, counting lags from 0. Step 1 reads consecutive periods. Step 2 of a weekly forecast with three lags reads the weeks ending 0, 14 and 28 days before the prediction date, so a later step skips periods between its lags. No lag reaches past the prediction date.

With a window in months, a prediction date on the 29th, 30th or 31st can move a lag's period up to three days early, since the lags are counted back through shorter months. Which periods move depends on the number of lags. A date up to the 28th is exact.

When a target combines months with fixed durations, each lag steps back far enough for both windows to finish by the previous cutoff. For example, combine windows of 0 to 1 month and 0 to 30 days for a June 1 prediction. The latest lag starts May 1. Its 30-day window ends May 31 and its month ends June 1. The preceding lag starts April 1.

## Defaults

| Setting | Model | Default | Larger values |
|---|---|---|---|
| context rows | relational | 1,000 | as many as `num_context_samples` asks for |
| context rows | tabular | sampled to 10,000, with a warning | as many as `num_context_samples` asks for; a direct `Request` is sent as given |
| rows scored per call | relational | 10,000 | as many as `rows_per_call` asks for |
| hops | relational | 2, or as `num_hops` / `num_neighbors` ask | at most 6, including the length of an explicit `num_neighbors` list |
| time drawing context examples | relational | 5 minutes | as long as `context_time_limit` asks, in seconds (Java `contextTimeLimit`) |
| step between context dates | relational | one window | as `context_step` asks, such as `{'days': 7}` |
| context examples a cap keeps | relational | the newest dates first | as many from each date, with `context_sampling='across_dates'` |

For a group, such as `FOR EACH orders.channel`, the model's input holds the newest rows of each group, as many as the first value of `num_neighbors`, so a group with many rows may need a larger first value.

Where a row has more linked rows than `num_neighbors` keeps, the newest are kept, compared to the fraction of a second, then the smaller key.
Of transactions 21, 22 and 23 at one instant, keeping two keeps 21 and 22.
A table with no key orders such rows by its other columns, in name order.
This is the same in memory and on every database.

A linked table with no time column is the exception.
A database or a custom data provider keeps its rows with the smallest keys, and in memory a pick seeded by `random_seed` is kept.
Of a user's tags 1, 5, 9 and on, `num_neighbors=[3, 3]` keeps tags 1, 5 and 9 on DuckDB, and tags 5, 13 and 17 in memory with the default seed.

A negative entry in `num_neighbors`, written as a number or as text such as `'-1'`, is refused before anything is read, as `INVALID_REQUEST` with reason `negative`: `each hop of num_neighbors is a number of neighbors, zero or more, and one given is -1`.
An expression that only works out negative, such as `'0-1'`, is not refused this way: it is caller-written code, which a database runs as written.

A context that keeps too few examples is drawn again, larger, until it has as many as were asked for, the source has no more rows, the draws would read more than 5,000,000 rows, or `context_time_limit` has passed.
A draw already reading when the time passes runs on; then the examples kept so far are the context, and `Request.context_report` says why drawing stopped.

A relational request for more entities than one call scores is gathered as several calls, each with a context of its own, and `predict()` sends one call per batch and returns one result.
Its `row_index` counts across the whole request, so `to_pandas()` gives the rows back in the order they were asked for.
A session scores those batches against the context it pinned, so the context is uploaded once.
`fit()` takes a request of one call, since a session pins one context.

The client checks these:

| Check | Value |
|---|---|
| forecast horizon | 1–10,000 steps, one call per step. Python callers can lower `sdm_client.decompose.MOST_PARTS` to cap the number of calls. |
| groups of a `FOR EACH` on a column that is not a key | 10,000 per request by default, or as `max_groups` asks (Java `maxGroups`); a request above it is refused before any model call. The warning `GROUP_CALLS` states the groups and model calls first. |
| model-managed `top_k` | 1–20 |
| client-ranked `RANK TOP k` | up to the number of scored candidates, with one part per distinct supplied candidate |
| a response body | at most 64 MiB |
| a call through Databricks model serving | 16 MB on the wrapped envelope, the gateway's own limit, checked before sending |

A call that fails ends the request.
The answers already paid for are carried on the error as `details['answered']`, and the rows they cover as `details['rows_answered']`, so the rest can be asked for again.
A forecast keeps its answered steps the same way, under `details['answered']`, numbered by step, with how many under `details['parts_answered']`.
A ranking keeps only the count, because an order over some of its candidates is a different answer.

Each forecast step or ranking candidate must fit in one call. With a PQL entity list such as `FOR users.user_id IN (1, 2)`, the listed IDs count toward `rows_per_call`. If you also supply `indices`, only the IDs retained from `indices` count. Each retained occurrence counts, including repeated IDs.
A ranking accepts supplied candidates from a foreign key, an event channel or a related product category reached through the dated events; the window then names the events' date with `ON`.

## Groups across tables

A group across tables, such as `FOR EACH (customers.gender, promotions.promotion_id)`, is read through its membership rows: one row for each summed row and each group it reaches.
The client holds these rows in memory, whether it builds them or [the source does](data-providers.md#groups-across-tables), so memory grows with the summed rows and the groups each one reaches.
A source that [reads them in full](data-providers.md#groups-across-tables-read-in-full-by-the-source) answers each read of these rows itself, and the client holds only the table of groups.
The client builds and holds the rows itself for these groups:

- A summed table keyed by several columns, or a path up a link of several columns, on a source that does not declare `group_member_paths`. No built-in source declares it.
- A path down a link of several columns, on every source.
- A summed table dated through a link, on SQLite.

A forecast, `ASSUMING` and `ON` a later date of the summed table work with such a group.
`ON` a linked table's date is refused where the summed table has a date of its own, as in any query.
A `num_neighbors` entry written as an expression, such as `'1+1'`, is refused for such a group on every source, as in memory.

On Postgres, Snowflake and Databricks the reads of such a group name every table under the source's schema, a table reached through a link too.
On Postgres a summed table with no date of its own, counted `ON` a date through its link, is read as on the other sources.

## A time in a key on SQLite

SQLite stores a timestamp as text.
A primary key of several columns with a timestamp part takes that stored text as the part's ID there, so a prediction comes back under the text, such as `('S1', '2024-01-09 00:00:00')`.
Other sources give the part as a timestamp.

## Aggregation windows open after the anchor and close on their last day

A window written `0, 30, days` covers `(anchor, anchor + 30 days]`. A row at
the anchor itself does not count; one a day later does; one exactly thirty days
later does; one thirty-one days later does not.

This behavior was measured against the engine's labels, not read from the
grammar. The test pinned the context anchor and placed one row at each offset
in turn. Results were read per anchor because the engine samples several;
pooling them answers a different question.

## There is no `run_mode`

The endpoint takes one, and this client derives it. It distinguishes only a
small context budget from a large one, so the four-value preset was a two-way
choice wearing a disguise: `debug` silently gave you `fast`, and `normal`
silently gave you `best`. Set the number you want instead:

```python
query.materialize(indices=[...], num_context_samples=500)
```

**The number is honoured, not rounded up to a bucket.** Asking for 500 gathers
500 labelled examples, although the admitting budget holds 1,000. A count that
only selected a bucket would be as decorative as the two ineffective preset
values.

Omit it on a relational request to use the smaller budget, up to 1,000
examples. This is the endpoint's long-standing default. Omit it on a
single-table `materialize()` with either `indices=` or `predict=` to use every
labelled row, up to 10,000. Above that, it samples 10,000 rows and reports
doing so. Use the argument to request more.

Ask for more than exists and you get what exists; there are only so many
labelled examples, and that is not an error. Zero, a negative, a fraction or a
string are refused by name.

**Which examples you get** when the count narrows: the first `n` of what was
gathered, and for a temporal question that is **not a sample across time**.

The engine gathers a block of entities per anchor date, newest anchor first,
and narrowing slices from the front. So the narrowed context is the most recent
anchors, in full, and the older ones are absent entirely. Measured on a
two-year history gathered over seventeen monthly anchors:
`num_context_samples=50` returned fifty rows carrying a single anchor date, the
newest; 200 returned the newest four anchors. Neither changed with
`random_seed`. A forecast narrows the same way, each of its steps around its
own anchor.

Entities *are* sampled, within each anchor block, and that part does follow
`random_seed`. It is the anchor dates that are not shuffled, so narrowing
trades history for recency rather than thinning the whole span. Recency is a
defensible default for a temporal model; plan for a recency window rather than
for a representative sample, and gather more context if you need the older
anchors. Or pass `context_sampling='across_dates'`: a narrowed context then
keeps as many examples from each anchor date, a date at a time, newest first.
Three dates of 600 examples each, narrowed to the default 1,000, keep 334, 333
and 333.

Snowflake samples rows without a warehouse seed.
`random_seed` is optional, and setting it does not make Snowflake's warehouse row sample reproducible.
Repeated predictions can therefore differ even with the same seed.

The same history rows can arrive in a different order in memory and through
a connector. The model can return different scores for those orders. To
compare results, keep the data source, context IDs, seed and anchor times
fixed.

## What a deployment serves

`capabilities()` describes **this client** and reports `source='sdk'`. It is
not read from the endpoint.

`models()` *is* read from the endpoint, so it is the endpoint's own answer. The
route it uses is supplied by the NIM runtime rather than by the Universal TFM
contract, so an endpoint that does not serve it gives a clear error rather than
a wrong answer. A client opened with `SDMClient.in_process()` has no endpoint,
and lists the models it can run.

There is more than one build of `kumo-relational`. The client declares the
broader build with six task kinds and seven output fields. A narrower build
serves only classification and regression, refusing the rest itself. The
contract has no capabilities route, so the client declares the broader set
and lets the narrower build reject unsupported requests.

## Explanation admission

`EXPLAIN PREDICT` augments the requested outputs; it does not make an empty `outputs=[]` valid.
A ranking with this prefix is refused at materialization before source gathering.
An explanation requested later through `predict(outputs=...)` is checked at prediction admission.
The optional Python model runtime checks its supported outputs before loading weights.

## Candidate prediction

Ordinary ranking materialization accepts 200 distinct candidates.
[Candidate prediction](candidate-prediction.md) streams one payload at a time
and accepts an explicit limit up to 5,000. Each scorable candidate still costs
one model call. Time and result-size budgets apply, and unscored values remain
unknown. An explicit threshold enables selection of multiple supplied labels.
