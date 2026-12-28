# Limits

The client does not enforce the endpoint's size limits: context rows, rows scored per call, request bytes and tables.
A deployment that raises them is not held back. Requests above an endpoint's configured limits may be refused by that endpoint or its gateway. NIM can return detailed limit advice. Databricks Model Serving preserves structured refusal codes but sanitizes some error text.

## In-process execution and preparation

`SDMClient.in_process()` has no HTTP endpoint enforcing deployment limits. The client retains conservative sampling and batching defaults, but does not impose a fixed maximum row count based on assumed hardware. Explicitly larger requests must fit available host and device memory. SDM's internal chunking does not guarantee that all inputs fit, including the client's earlier sampling and conversion work.

`query.materialize(..., lag_timesteps=3)` requests three historical target-feature columns. Preparation grows with the number of examples and lag columns, before any model call. Choose the history length needed for the task. Input, date-range and overflow validation remain in place, without a separate fixed lag-memory budget.

## Defaults

| Setting | Model | Default | Larger values |
|---|---|---|---|
| context rows | relational | 1,000 | as many as `num_context_samples` asks for |
| context rows | tabular | sampled to 10,000, with a warning | as many as `num_context_samples` asks for; a direct `Request` is sent as given |
| rows scored per call | relational | 10,000 | as many as `rows_per_call` asks for |
| hops | relational | 2, or as `num_hops` / `num_neighbors` ask | at most 6, including the length of an explicit `num_neighbors` list |
| time drawing context examples | relational | 5 minutes | as long as `context_time_limit` asks, in seconds (Java `contextTimeLimit`) |

A context that keeps too few examples is drawn again, larger, until it has as many as were asked for, the source has no more rows, the draws would read more than 5,000,000 rows, or `context_time_limit` has passed.
A draw already reading when the time passes runs on; then the examples kept so far are the context, and `Request.context_report` says why drawing stopped.

A relational request for more entities than one call scores is gathered as several calls, each with a context of its own, and `predict()` sends one call per batch and returns one result.
Its `row_index` counts across the whole request, so `to_pandas()` gives the rows back in the order they were asked for.
A session scores those batches against the context it pinned, so the context is uploaded once.
`fit()` takes a request of one call, since a session pins one context.

The client checks these:

| Check | Value |
|---|---|
| calls a question asked in parts makes (`sdm_client.decompose.MOST_PARTS`) | 200, one per candidate or step |
| `top_k` | at most 20 |
| a response body | at most 64 MiB |
| a call through Databricks model serving | 16 MB on the wrapped envelope, the gateway's own limit, checked before sending |

A call that fails ends the request.
The answers already paid for are carried on the error as `details['answered']`, and the rows they cover as `details['rows_answered']`, so the rest can be asked for again.
A forecast keeps its answered steps the same way, under `details['answered']`, numbered by step, with how many under `details['parts_answered']`.
A ranking keeps only the count, because an order over some of its candidates is a different answer.

**A question asked in parts is not batched.** A ranking is asked as one call per candidate and a forecast as one per step, and `MOST_PARTS` counts those calls.
More entities than one call scores is refused for both, before anything is gathered.

## One table in its source, asked of the tabular model

`query.materialize(..., model=KumoTabular())` on a `Schema.from_source` schema of one table gathers the request in the source.
The table is not read whole where the source answers the lookup, the count and the sample itself and every row it draws has a target. What is read otherwise is said below.
Name the model, because a schema over a source goes to the relational model otherwise.

The source answers three requests: a lookup of the rows to score by key, one count of the rows that have a target, and one sample of those rows for the context.
Rows without a target are filtered out by the source, and the sample is reduced there.
A row has a target when the target is not null and, for a float column, is a finite number.
A NaN is no target, as in rows read into memory, so the count and the sample carry `target >= -1.7976931348623157e308 AND target <= 1.7976931348623157e308` beside `IS NOT NULL` for a float or a decimal target.
A decimal target carries them because a Postgres `numeric` can hold a NaN.
The count is therefore the number of rows the context can draw from, less the scored rows that have a target.
An infinite target is left out the same way, where `Schema.from_data` refuses the request.
SQLite stores a NaN as NULL, so `IS NOT NULL` already leaves it out, and SQLite is sent `IS NOT NULL` alone. It orders text past every number, so the comparison would leave out a target that is text, which a SQLite column of numbers can hold.
A source of your own that does not declare `Compare` in `Capabilities.filters` is sent `IS NOT NULL` alone, whether it answers the count and the sample itself or the core answers them from its scans.
Its count then includes NaN rows. A source may also return more rows than a comparison holds for. Whenever a row drawn has no target, every row with a non-null target is read, and the rows that have a target are counted and reduced in the core, so the context is of labelled rows whatever the source declares.
A source that was sent the comparisons is first asked for one more count, of the rows with a non-null target. A source that was sent `IS NOT NULL` alone has given that count already and is asked for no other.
So for a source that answers the sample itself and declares no `Compare`, one NaN or infinite target among the rows drawn means every row with a non-null target is read, which can be most of the table. Declare `Compare` to keep the read to the context. On SQLite one infinite target among the rows drawn means the same read.
A request that a source of your own does not declare is answered from its scans, within its `Capabilities.fallback`, and refused with `UNSUPPORTED_REQUEST` past it. A scan is not reduced to the rows asked for. A lookup answered from scans reads every row of the table. A count and a sample answered from scans each read every row with a non-null target, the count its target column alone. Declaring `Compare` leaves the NaN and infinite rows out of those two reads. The core orders the rows of a scan by every column before it draws, so the draw does not depend on the order the scan returned them in. A sample answered from scans is therefore refused for a table that holds a text column, unless the source declares `Capabilities.fallback_text_order`, which is unset by default. A lookup answered from scans is refused the same way for a text key, since the core compares the keys. A count answered from scans is not refused.

The rows returned for a context of `size` rows:

| Call | Rows returned |
|---|---|
| `indices=[...]` | `size`, plus the scored rows that have a target, plus the rows scored, plus one count |
| `predict=<frame>` | `size`, plus the table's rows that have a target and a key the frame holds, plus the key and target of the rows the frame's keys name, plus one count |

`size` is `num_context_samples`, or 10,000 when it is left out, or every row with a target when the table has fewer.
A scored row that has a target would otherwise be context for itself.
The sample is drawn that many rows larger, the scored rows are dropped, and the rest is cut back to `size` by a seeded draw, so no key is likelier to be cut than another.
Each run also describes the table first, as every run over a source does.
SQLite keeps a type per value, so its description reads up to 1,000 rows.

The sample is drawn with the seed 42 on every call, or with a source's `Capabilities.max_seed` where that is smaller, and this route takes no `random_seed`.
The same call returns the same context while the table is unchanged:

| Source | How the sample is drawn |
|---|---|
| DuckDB | a reservoir sample of the filtered rows, `REPEATABLE (42)` |
| SQLite | the filtered rows ordered by a hash of the key and the seed, then `LIMIT` |
| PostgreSQL and Lakebase | `setseed` from the seed, then `ORDER BY random() LIMIT` in the same session |
| Databricks | `TABLESAMPLE (p PERCENT) REPEATABLE (42)`, then `LIMIT`. The percentage is sized from the count. A sample that comes back short is asked again, up to three more times, each four times larger |
| Snowflake | the filtered rows ordered by `HASH(key, 42)`, then `LIMIT`, at most 1,000,000 rows |
| your own `Source` | as your `sample_entities` answers. From scans, the core orders the rows itself and the draw repeats |

On Databricks the rows kept are the first the sample returns, as on the relational route.

The request is the one the same rows give through `Schema.from_data`, with these differences:

- The context is in key order, a number by its value. Rows that share a key or have none are ordered by their other columns, so the order does not depend on how the source returned them. `Schema.from_data` keeps the frame's order.
- A reduced context holds the rows the source drew, not the rows a draw over the frame would pick.
- `num_context_samples` is taken with `predict=<frame>`. In memory it is refused, because the schema's table is the context there.
- A column that holds no value in the context is typed as its source describes it. In memory it is typed as the frame holds it. The two differ when the whole column holds no value. pandas then holds a `DECIMAL` as objects, which read as text, and the SQLite driver reads any column as integers.
- A column a source types by the values a read holds is typed from the rows gathered. In memory it is typed from the whole table. SQLite types every column this way, and Snowflake a `NUMBER` with no fraction. So a Snowflake `NUMBER(38,0)` is 64-bit integers where every gathered value fits. A DuckDB `UBIGINT`, `HUGEINT` or `DECIMAL(38,0)` is 64-bit integers the same way. Where a gathered value does not fit, it travels as text, and the request is refused while the schema says the column is numerical, since text cannot mean a number. Set the column's `stype` to `categorical` to score it. In memory the column is then text and the rows are scored. A SQLite column of numbers and text that the schema describes as text is text in every request, as in memory. One the schema describes as numbers is typed by the rows gathered, as text where one of them holds its text and as numbers where none does. Where the schema says the column is numerical, a request whose rows hold its text is refused, since text cannot mean a number. In memory the column is text. The schema describes such a column as numbers where it is declared as a number, or where the 1,000 rows read to describe it hold no text. Where a SQLite column holds reals beside text, its driver writes a real as `1.500000e+00` in the first 1,024 rows of a read and as `1.5` after them, and a whole number read after a real as `1.000000e+00`. So one value can be written in two ways, in a request as in memory. A key that holds reals beside text in the rows gathered is refused, since a row scored could then not be told from the rows drawn. A SQLite key that holds whole numbers further from zero than 2^53 beside reals is read as doubles. Two such keys can then read as one, and a row scored by one of them can stay in the context. Key the table on a column of one type. A key column declared as text holds no number and is never refused this way. The driver also fails a read whose first 1,024 rows hold only numbers in a column where a later row holds text. The request then fails with `the data source failed`, as reading the table into memory fails.
- `indices` are cast to the key's type, as on the relational route, so `'1'` names the key `1`. In memory `'1'` is not in an integer column. Whole numbers named beside a float are sent as text where one of them is further from zero than 2^53. Text names the nearest float of a float key, so `[9007199254740993, 1.0]` names the keys `9007199254740992.0` and `1.0`, where `9007199254740993` alone is refused. A float written with an exponent is no integer, so `[9007199254740994, 1e10]` is refused for an integer key. A SQLite key column declared with no type, or as `BLOB`, that holds numbers beside text is read as text, and an index there names a text key only. SQLite compares a number with text as two values in such a column, so the index is reported as not in the table.
- The ids of a `predict=<frame>` are not cast. They only leave a row out of the context, and they are compared by value, as in memory. A number is the same number in every type that holds it exactly, so `1`, `1.0` and `Decimal('1.00')` name one row. A number the key's type would round names no row, and text is never a number, except on SQLite as said below. A `numpy.longdouble` or a `Fraction` is the double it is exactly. One that no double holds exactly names no row, where in memory `Fraction(1, 10)` names the decimal key `0.10`. In memory a `numpy.longdouble` equals no decimal key, and one wider than a double fails in pandas with a `TypeError` against a signed integer key. A `uuid.UUID` or an `ipaddress` address or network names the row whose key is its text, which is how Postgres hands a `uuid`, an `inet` or a `cidr` key over. An id that is no key's value leaves nothing out and is not refused, with two exceptions. The database can refuse an id it cannot read as the key's type, as the next point says. On SQLite an id that is text written as a real, such as `'1.500000e+00'` or `'inf'`, is refused for a key column not declared as text, since it could name a real the driver writes another way. A number of more than 76 digits is compared only where a double holds it exactly. A row is left out where the source finds it by the id, and also where its key as the request carries it is the id. The second matters on SQLite, which holds a number in one row and text in another of one key column, and whose driver hands a read over as numbers or as text by the values it holds. So on SQLite an id and a key are the same where the text that writes each in full is the same. `2` and `'2'` both name the row whose key is the number 2, and the row whose key is the text `'2'`. In memory `2` names only a number and `'2'` only text. A reduced context is short by the rows left out that way, since the draw is sized by the rows the source found. A source of your own that declares `column_types_are_affinities` in its `Capabilities` is compared as SQLite is. There `2` also leaves out the row whose key is the text `'2'`, and an id that is text written as a real is refused.
- A database can refuse an id it cannot read as the key's declared type, and the request then fails with `PROVIDER_ERROR`, with `indices` and with a frame. DuckDB and Postgres refuse text that is no UUID for a `uuid` key, for example, and Postgres refuses text longer than a `varchar(n)` key holds. The relational route fails the same way. In memory such an id is no key's value.
- A key of numbers the source hands over as their exact text, such as a Postgres `NUMERIC` of no declared scale, is read as the numbers it writes. An index or a supplied id names the row holding exactly that number, and the context is in the order of the numbers. The request carries such a key as its text. In memory it carries the double pandas makes of it.
- A key that more than one row holds cannot be scored, with `indices` or with a frame that carries the key. The message says to keep one row per value, or to key the table on a column that identifies a row. In memory every row holding the key is scored.
- A context row whose key is missing or repeated is a row like any other. It is counted, it can be drawn, and it is never left out as scored. The draw is not even over such rows where it orders by a hash of the key. SQLite draws the rows whose integer key is missing first and rows that share an integer key together, and Snowflake draws rows that share a key, or have none, together. Such rows reach this route when the schema was built with `check_keys=False` or the key repeats in at most 1% of rows. A key set after `Schema.from_source` is never checked, and the key of a semantic model is always set that way.
- `request.schema` describes the gathered rows. It names your schema's key and time columns and says what your schema says each column means. It is not a copy of your schema.

Views and calculated SQL columns are read through the same three requests.
A semantic model, such as a metric view or a semantic view, is read the same way when its schema holds one table.
That is a model of one table, or one table kept of a larger model with `Schema.from_source(model, {name: name})`, in Java `FromSourceOptions.builder().table(name)`.
`model` there is the semantic model itself, `source.semantic_model(...)`, since the source it was made from reads the table without the model's filter.
Each of the three requests reads the table through the model's filter and expressions, so a row the model leaves out is never scored, counted or drawn.
A semantic model declares no key, so set the table's primary key first.
A schema of several of its tables is refused, because the tabular model reads one table. The message names both ways out, the relational model or one table kept.
This is tested on the Databricks metric view stand-ins. A Snowflake semantic view takes the same path in the core and has no test of its own here.

Java gathers the same rows through the same three requests and scores the rows the lookup returns, one for each index in the order asked, as Python does.
It sends the key column of a table of rows to score in the type the table holds it in. On a source, Java matches a supplied id to a key by exact value as Python does, where Java's in-memory route also matches text that spells the number.
A NaN target is no label on a source, where Java's in-memory route takes it as one, so the same table can give a smaller context on a source.
It refuses what Java's in-memory route refuses, in that route's words, with two exceptions for `indices`.
An index the key's type cannot hold is refused in the core's words, and text that spells a key another way, such as `"01"`, names it, since `indices` are cast to the key's type as in Python.
A query the table cannot answer, asked with `indices`, is refused with the core's diagnostics.
A table of rows to score must carry the key column, `numContextSamples` is taken with that table, and Java does not warn when the default size reduces the context.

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
anchors.

Snowflake samples rows without a warehouse seed.
`random_seed` is optional, and setting it does not make Snowflake's warehouse row sample reproducible.
Repeated predictions can therefore differ even with the same seed.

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
