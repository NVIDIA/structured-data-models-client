# Writing the query

A predictive query is the question. On the relational model the task is never
an argument: it follows from what the query asks for, and getting the query
right is the whole job. (On `kumo-tabular`, where a target of whole numbers
could be either, `materialize(task=...)` settles it.)

## Planning a relational query

Use `PREDICT target FOR EACH table.column`. When the question names
an entity, group by its primary key even if it has a readable name.
Two entities can have the same name. Group by a name or another
attribute only if the user requests that attribute. Quote each identifier containing spaces or punctuation
with backticks, as in `` `table name`.`field name` ``. The output has one answer
per distinct group value, even for a non-key on the event table itself.
A separate entity table is unnecessary. For a complete composite primary
key use `FOR EACH table.(key1, key2)` in declared order. Two unrelated
grouping dimensions cannot be substituted for that key.

A static attribute of the group itself needs no links or time columns.
A related static attribute can be the target directly when each entity
links to a single value, as in `PREDICT parent.label FOR EACH child.id`.
Use `PREDICT table.attribute FOR EACH table.key`. For a future interval
use `SUM(table.amount, 0, 7, days)` for a seven-day total or
`COUNT(table.*, 0, 7, days)` for a row count. Add `> 0` for whether any
row occurs. `AVG` averages the matching rows over the interval.
Repeated future steps use
`FORECAST n TIMEFRAMES` after a supported aggregate. A single total over
several days is one interval. Only repeat when separate answers for
successive intervals are requested.

For the distinct values most likely to occur for each group, use
`LIST_DISTINCT(table.column, 0, 7, days) RANK TOP 5` for five results
over the next week. The target is the event column holding those values.
The caller supplies candidates separately at prediction time. The model
scores each candidate by the probability it occurs at least once in the
whole window. No stored score column is needed. Return one list per group.
Ranking by a sum, frequency or stored score is a different task that
`RANK TOP` cannot express. If the ranking criterion or list size is
unclear, ask for the missing choice.

Filter events inside the aggregate, for example
`COUNT(t.* WHERE t.kind IN ('A', 'B') AND t.cost > 0, 0, 7, days)`.
A filter can use a column of a parent reached by a foreign key.
Text comparisons are case sensitive. Use `IS NULL` for missing values.
A `WHERE` after `FOR EACH` selects training examples. Supply the entities
to score separately.

Choose the relationship and the timestamp independently. Both are options
on `PredictiveQuery`, outside the PQL text.

- `via` selects the path using its foreign key names. Relationships can be
  traversed in either direction across several tables. With parallel links,
  use the requested role, for example `via=['journeys.arrival_port']`.
  This groups by arrival port even if the only event time is departure.
  Never infer a role from a default timestamp or the shared parent key.
  A foreign key with a date in its name is still a join key. Choosing a
  relationship does not request a new timestamp.
- `window_on` selects a table by name. Its time column sets the window even
  when the aggregate counts rows of a different table. An intermediate
  table can supply that clock. For example, to count linked documents
  per reader by access time, use
  `PREDICT COUNT(documents.*, 0, 7, days) FOR EACH readers.id` with
  `window_on='accesses'`. This works even if documents have a creation
  time. Keep the named table in `COUNT` across any number of joins.
  Counting rows of a linking table or distinct identifiers can give a
  different answer.
- Omit unnecessary options. If a join or timestamp choice is ambiguous,
  check the options the SDK allows. Ask only when the requested role or
  date does not distinguish them. Use the single eligible time column
  automatically. A timestamp outside the path has no bearing on the choice.

## The shape

```
[ EXPLAIN ] PREDICT <target> [ RANK TOP k | CLASSIFY | FORECAST n TIMEFRAMES ]
(FOR EACH | FOR) <entity>
[ ASSUMING <condition> ]
```

`EXPLAIN PREDICT …` adds `'explanation'` to the ordinary requested outputs.
Explicitly including that output too is allowed; `outputs=[]` remains invalid. A ranking refuses it; a forecast explains each step.

`CLASSIFY` is in the language and **not reachable on these models**. It takes
a multicategorical target, and that is the one thing these models will not
answer about, so every way of writing it refuses. An ordinary target is not
multicategorical, and the refusal lists what would have been:

```
PREDICT COUNT(orders.*, 0, 30, days) CLASSIFY FOR EACH users.user_id
→ Target 'COUNT(orders.*, 0, 30, days)' is not multicategorical. Either drop
  the problem type CLASSIFY OR change the target to a multicategorical column,
  'LAST'/'FIRST' aggregation of a multicategorical column, or a
  'LIST_DISTINCT' aggregation.
```

Two of the targets it suggests are `FIRST` and `LAST` of a multicategorical
column, which are multicategorical too, and refused as it is. The other two
are refused for being multilabel — as a `LIST_DISTINCT`:

```
PREDICT LIST_DISTINCT(orders.item, 0, 30, days) CLASSIFY FOR EACH users.user_id
→ Foundation Model queries do not support multilabel tasks. Use
  `LIST_DISTINCT` on a foreign key column to make a link prediction query. Or
  ask about one value at a time, as in COUNT(t.* WHERE t.c = 'v', 0, 30, days)
  > 0.
```

or as a column declared multicategorical:

```
PREDICT users.segment CLASSIFY FOR EACH users.user_id
→ Foundation Model queries do not support static multilabel classification.
  To predict one class, drop CLASSIFY; to predict over time, give the target a
  window.
```

Drop the clause. For several ranked answers, use `LIST_DISTINCT` with
`RANK TOP k` and supply the candidates.

So the two clauses worth knowing are `RANK TOP k` and `FORECAST n TIMEFRAMES`,
and each is narrower than it looks:

| Clause | Least | Most |
|---|---|---|
| `RANK TOP k` | `1` | the candidates |
| `FORECAST n TIMEFRAMES` | `1` | `10000` |

`k` selects how many scored candidates come back. For example, you can rank
the top 25 of 30 supplied channels. Ordinary `materialize` accepts up to 200
distinct candidates. `SDMClient.predict_candidates` streams them with the
same default. Set `max_candidates` explicitly for up to 5,000, subject to
the time budget and one million entity-candidate pairs. The model's own
`top_k` limit of 20 applies to model-managed top-k.

A forecast takes one call per step, up to the 10,000-step maximum. In Python,
set `sdm_client.decompose.MOST_PARTS = 30` to limit a forecast to 30 calls.
For either clause, the entities scored in each part must fit in one call.
When the query uses `FOR ... IN (...)`, `rows_per_call` counts the rows of
`indices` retained by that list, including repeated IDs.

Past the top of the forecast's range the refusal names the bound:

```
FORECAST 10001 TIMEFRAMES exceeds the maximum of 10000.
```

Each clause also takes only one shape of target. A forecast asks the same
quantity again and again, so neither a plain column nor a comparison can be
forecast:

```
FORECAST is only supported for numerical targets.
FORECAST can only be used with targets that have a forward-looking time range
```

A ranking asks which supplied candidates an entity reaches in the window.
Use `LIST_DISTINCT` over a foreign key, an event value such as a sales channel,
or a category reached from the event. For example, `LIST_DISTINCT(items.kind,
0, 30, days)` can rank product categories for users linked to items through orders. A numerical
sum asks a different question and cannot be ranked:

```
Target 'SUM(orders.price, 0, 30, days)' is not multicategorical. Either drop
the problem type RANK OR change the target to a multicategorical column
```

Every query names columns as `table.column`, and `table.*` for the rows of a
table rather than a column of it. A keyword may be written in upper case or in
lower case, and in nothing in between: `PREDICT` and `predict` both parse,
`Predict` does not, and nor does a time unit spelled `Days`. The examples here
use upper case for the language and lower case for your names.

## The target decides the task

Each line below was resolved against a schema and the resulting
`request.task.kind` read back:

| Target | Task | Calls |
|---|---|---|
| `COUNT(orders.*, 0, 30, days)` | `regression` | `1` |
| `SUM(orders.price, 0, 30, days)` | `regression` | `1` |
| `COUNT(orders.*, 0, 30, days) > 2` | `binary_classification` | `1` |
| `users.segment` | `multiclass_classification` | `1` |
| `COUNT(orders.*, 0, 30, days) FORECAST 3 TIMEFRAMES` | `regression` | `3` |
| `LIST_DISTINCT(orders.item, 0, 30, days) RANK TOP 2` | `binary_classification` | `4` |

`users.segment` is multiclass because of how the schema reads it, not how many
values it holds: a column read as a category is a multiclass question even
holding two. A binary one comes from a comparison and from nothing else here.

Whole numbers are the case to check, because the two ways of building a schema
read them differently. `Schema.from_data` keeps a column of ones and zeroes
numeric, asks it as a regression, and warns that it is doing so.
`Schema.from_source` reads the same column out of a warehouse as a category,
because few distinct values in a sampled column is what a category looks like
there, and chooses a multiclass task. Either way the
column says which it is, and saying so settles it:
`schema['users']['segment'].stype = 'categorical'`.

The last two are worth reading twice. A forecast and a ranking are not single
calls with their own task kind: a forecast is asked as one regression per step,
and a ranking as one classification per candidate — three steps and four
candidates in the rows above. `request.parts` holds those calls and is `None`
when there is only one, while `request.context_rows` and `request.predict_rows`
count across all of them.

So a comparison makes a classification out of a quantity. `COUNT(...) > 2` asks
whether, not how many, and that is usually the question worth asking.

## Aggregations

The language has nine, and **the foundation model answers all nine**, each
over the rows an entity's window holds:

| Aggregation | |
|---|---|
| Answered | `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, `LIST_DISTINCT`, `COUNT_DISTINCT`, `FIRST`, `LAST` |

`COUNT_DISTINCT` counts the distinct values (0 with no row), and `FIRST` and
`LAST` take the value of the earliest and the latest row, the least and the
greatest of rows at the same time. A number's `FIRST` or `LAST` is a
regression, a category's or a key's a class of its values.

## Precision and input types

`SUM` adds values exactly and `AVG` divides that exact sum by the count, then
rounds the result once to float32 for the model. Source column types stay
unchanged. Existing input conversions still apply: floating-point inputs are
converted to float32 before aggregation, while integers and decimals retain
their exact values for the calculation. Row order does not change the total.
A decimal total of `0.1` therefore becomes `0.10000000149011612`, normal
float32 rounding. If a sum or mean of finite inputs exceeds the finite
float32 range, the client returns a range error. Rescale the values before
aggregating them.

```
PREDICT SUM(orders.channel, 0, 30, days) FOR EACH users.user_id
→ Aggregation SUM can only operate on integers and floats, but
  orders.channel has data type string.
```

That is a rule of its own: **`SUM`, `AVG`, `MIN` and `MAX` aggregate a number,
not a category.** A category is asked about with `FIRST`, `LAST`,
`COUNT_DISTINCT`, or a windowed `LIST_DISTINCT` with supplied candidates.

**Give `LIST_DISTINCT` the clause `RANK TOP k`.** On a foreign key, leaving
out the ranking clause asks for candidate-free temporal link prediction,
which no released model serves:

```
PREDICT LIST_DISTINCT(orders.item, 0, 30, days) FOR EACH users.user_id
→ candidate-free temporal link prediction ('temporal_link_prediction') is not
  served by any released Kumo Relational model. Use RANK TOP k with
  candidates= to rank an explicit candidate set.
```

That is what `RANK` is for: it asks the same question as one classification
per candidate, which the endpoint does serve.

## Window bounds

```
AGGR(column, start, end, unit)
AGGR(column, start, end)
```

`start` and `end` are a window measured from the moment being asked about, and
`unit` is one of `days`, `weeks`, `months`, `hours`, `minutes`, `seconds`.
Leave it out and the window is in days.

**The window is not optional.** The language also allows `AGGR(column)`, and
the model will not answer it:

```
TARGET aggregation SUM(orders.price) is missing a time range. A foundation
model has no static aggregation
```

What a target may be without a window is a column, as `users.segment` is, or
a condition over one: `PREDICT users.segment = 'a' FOR EACH users.user_id` is a
binary classification and needs no window. It is aggregating that needs one.

`start` must be strictly smaller than `end`: `0, 0` and `30, 30` are refused,
and so is `30, 0`, which asks backwards.

**The window is the future, and both ends must be non-negative.** `0, 30, days`
is the thirty days after the anchor — and the anchor is **not today**. Left
unsaid it is the latest timestamp on the selected event clock, so on
data that stops in April you are asking about May, whenever you run it. Say
`materialize(..., anchor_time=pd.Timestamp('2026-09-01'))` to ask from a
moment of your choosing. A target reaching backwards is refused:

```
PREDICT COUNT(orders.*, -30, 0, days) FOR EACH users.user_id
→ COUNT(orders.*, -30, 0, days) looks back from the prediction time, so its
  answer is already in the data and there is nothing to predict. To forecast,
  give it a window that starts at 0 or later, such as 0, 30, days. To choose
  the entities by their recent activity, put it in WHERE instead, such as WHERE
  COUNT(orders.*, -30, 0, days) > 0.
```

That is the one rule that catches people, because the past is where the data
is. The past is what the model reads as context; the query asks about what has
not happened.

## A plain column of another table

A column of a table the entity's row reaches by links up, one value for each
entity, can be the target or be named in a filter:
`PREDICT items.kind FOR EACH orders.order_id` reads each order's item and
predicts its kind, and the column is kept out of what the model reads. Inside an
aggregation's filter the same holds for the aggregated rows: `COUNT(orders.*
WHERE items.kind = 'a', 0, 30, days)` reads each order's item and keeps those of
kind `a`. The column is read as its row is now, whatever the anchor time.

A column of a table the entity's row reaches down a link holds many values for
one entity, and is refused as the target:

```
PREDICT orders.price FOR EACH users.user_id
→ Encountered an error, we have found multiple 'price' values in the 'orders'
  table for a single 'users'. ...
```

Aggregate it instead: `SUM(orders.price, 0, 30, days) FOR EACH users.user_id`
crosses the same link.

## Which entities get scored

**`materialize()` decides that, not the query.** This is the part of the
language most likely to be read wrongly, so it is worth being blunt.

`indices` names the entities to score, by key. One of `indices` or `predict` is
always required — there is no all-rows default, because it would silently score
a whole table — and `predict=` takes a frame of rows the tables do not hold,
which only a single-table schema supports.

Two clauses look like they narrow that set, and only the first does:

- `FOR users.user_id IN (1, 2)` **narrows `indices`**: the entities scored
  are the indices the list names, and the client says which it left out.
  Asked with `indices=[2, 3]`, entity 2 is what comes back; with
  `indices=[3]`, nothing is left to score and the request is refused.
- `FOR EACH users.user_id WHERE users.segment = 'a'` selects the **labelled
  examples the model learns from**, not the entities scored.

The client says so when you combine the second of those with `indices`:

```
the entity filter "users.segment = 'a'" selects the labelled examples the
model learns from, and does not narrow the 1 rows named for scoring. Those are
scored as given, whether or not they satisfy it. Pass only indices that
satisfy the condition if that is what you meant.
```

So to score a particular set of entities, pass that set as `indices`. Use the
entity filter to choose what the model learns from, which is a different
question and a useful one.

## Filtering what is counted

A `WHERE` inside an aggregation narrows the rows it reads, which is different
from narrowing the entities:

```
PREDICT COUNT(orders.* WHERE orders.price > 50, 0, 30, days) FOR EACH users.user_id
```

As with the aggregations, the language offers more comparisons than the model
answers:

| Comparison | |
|---|---|
| Answered on any value | `=`, `!=`, `IS`, `IS NOT`, `IN` |
| Answered on numbers and times only | `<`, `<=`, `>`, `>=` |
| Answered on strings only | `LIKE`, `NOT LIKE`, `CONTAINS`, `NOT CONTAINS`, `STARTS WITH`, `ENDS WITH` |
| Parsed, then refused | `IS IN` |

String filters are case-sensitive. They work on categorical strings and
`text` columns, including columns with more than 64 distinct values. A text
column can be filtered even when the model does not use it as a feature.
Equality, membership and null checks also work on text. Ordered comparisons
such as `name < 'shoe'` are refused.

Use `CONTAINS 'shoe'` for a substring, `STARTS WITH 'shoe'` for a prefix,
and `ENDS WITH 'shoe'` for a suffix. `LIKE` accepts a literal or those same
forms: `'shoe'`, `'shoe%'`, `'%shoe'`, and `'%shoe%'`. Internal wildcards,
`_`, and escapes are refused. `LIKE '%'` matches every non-null string.

`IS` and `IS NOT` accept a value or `NULL`. `IS IN` is the old spelling of
`IN` and is refused with:

```
Operator IS IN is deprecated. Please use operator `IN` instead.
```

Combine conditions with `AND`, `OR`, `NOT` and parentheses. A list is written
`(1, 2, 3)` and needs at least two elements.

Choose explicitly whether missing values count. `NOT (orders.channel = 'web')`
includes a missing channel, while `orders.channel != 'web'` excludes it.
These are the existing PQL rules, including when a SQL source runs the query.
Use the condition inside the aggregation's `WHERE`:

- Exclude missing channels: `orders.channel IS NOT NULL AND orders.channel != 'web'`.
- Include missing channels: `orders.channel IS NULL OR orders.channel != 'web'`.

For example, count non-web orders, including those with no channel recorded:

```
PREDICT COUNT(orders.* WHERE orders.channel IS NULL OR orders.channel != 'web', 0, 30, days) FOR EACH users.user_id
```

## Asking a counterfactual

`ASSUMING` asks the question under a condition that is not true yet. The
condition must carry a time window of its own, because it is about the same
future the target is:

```
PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id
ASSUMING SUM(orders.price, 0, 30, days) > 100
```

A static condition is refused and says why:

```
ASSUMING users.segment = 'a'
→ ASSUMPTION condition users.segment = 'a' has no time range but a temporal
  aggregation is required.
```

## On kumo-tabular

The same language, cut down to a column of one table as the target. Every
clause above is refused there. It has its own reference:
[`../sdm-tabular/references/pql.md`](../sdm-tabular/references/pql.md).

## When it will not parse

A refusal is a `StructuredDataError` naming the row and column it stopped at.
Read the column number: it points at the token, not at the clause.

```
PREDICT COUNT(orders.*, 0, 30, days, 3) FOR EACH users.user_id
→ [INVALID_REQUEST] ... Expected ')' to close the aggregation, but found ','
  at row 1, column 35.
```

That one is a forecast written as a fifth argument. Forecasts are
`FORECAST n TIMEFRAMES`, after the target.
