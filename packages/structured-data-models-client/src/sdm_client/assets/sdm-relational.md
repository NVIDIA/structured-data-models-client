<!-- Generated from skills/sdm-relational by scripts/sync_text2pql_skill.py -->

## Translating a question

Identify the measure, the output group, any event filters and the time
period. Keep each choice intact. A static attribute needs no forecast
horizon. For a future total or count, ask for the horizon if it is missing.
The prediction date is supplied separately. A relative interval is enough.

- First check that the schema records the requested facts. A named
  measure, grouping dimension or filter attribute absent from the schema
  makes the request unsupported. Do not search unrelated columns for a
  substitute. Decline unrelated tasks and multiple independent targets.
- Ask one short question if the user left out a choice that changes the
  answer, such as which metric to predict. Ask about the business choice,
  never PQL syntax. When the user names a table and a measure, use them
  literally. Do not ask whether they wanted a different measure.
- Use exact schema names. Respect the physical unit of a measure. A numeric
  column can have a categorical semantic type because it has few distinct
  values. Let the SDK check whether an aggregation is valid.
- Look up category spellings on the column that represents the requested
  attribute. Use the exact stored spelling of a clear match, including
  capitalization. Keep an explicitly requested literal exact. Ask if
  more than one stored value could fit. Check every text value in a list.
  If a preview lacks a value, try the exact spelling when known. A sample
  cannot prove absence. Grouping alone requires no lookup.
- Validate against the actual graph. When the SDK reports an error, correct
  the query without changing the question. A valid query can still answer
  the wrong question. Compare its meaning with the request.

## Planning a relational query

Use `PREDICT target FOR EACH table.column`. The output has one answer
per distinct group value, even for a non-key on the event table itself.
A separate entity table is unnecessary. For a complete composite primary
key use `FOR EACH table.(key1, key2)` in declared order. Two unrelated
grouping dimensions cannot be substituted for that key.

A static attribute of the group itself needs no links or time columns.
Use `PREDICT table.attribute FOR EACH table.key`. For a future interval
use `SUM(table.amount, 0, 7, days)` for a seven-day total or
`COUNT(table.*, 0, 7, days)` for a row count. Add `> 0` for whether any
row occurs. `AVG` averages the matching rows over the interval. A ranking
uses `LIST_DISTINCT(table.column, 0, 7, days) RANK TOP 5`
with candidates supplied separately. Repeated future steps use
`FORECAST n TIMEFRAMES` after a supported aggregate.

Filter events inside the aggregate, for example
`COUNT(t.* WHERE t.kind IN ('A', 'B') AND t.cost > 0, 0, 7, days)`.
Text comparisons are case sensitive. Use `IS NULL` for missing values.
A `WHERE` after `FOR EACH` selects training examples. Supply the entities
to score separately.

Choose the relationship and the timestamp independently. Both are options
on `PredictiveQuery`, outside the PQL text.

- `via` selects the path using its foreign key names. Relationships can be
  traversed in either direction across several tables. With parallel links,
  use the requested role, for example `via=['journeys.arrival_port']`.
  This groups by arrival port even if the only event time is departure.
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
