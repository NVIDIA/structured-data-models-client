# Which columns an aggregation takes (B18)

Since then, `MIN` and `MAX` of a text category, an ID held as text or a boolean are refused, as the target and in a filter.
Of a category or an ID held as numbers they are a number, a regression.
A date's `MIN` or `MAX` compared with a date is a target, a yes-or-no question.
Where the table below says otherwise, this holds.

## Problem

- `COUNT(orders.note, ...)` is refused for a text or category column, though a count is always a number.
- `MIN` and `MAX` of a text, category or time column are refused, even inside a `WHERE`.
- `MIN` and `MAX` of an ID stored as a number are sent as regression; `FIRST` and `LAST` of it as multiclass.
- `LIST_DISTINCT` of a column that is not a key is refused, even with `RANK` and candidates.

## Rule

| Aggregation | numerical | category or ID | time or free text |
|---|---|---|---|
| `COUNT`, `COUNT_DISTINCT` | count | count | count |
| `SUM`, `AVG` | regression | regression | refused |
| `MIN`, `MAX` | regression | multiclass (a category stored as numbers: regression, Q7) | value only |
| `FIRST`, `LAST` | regression | multiclass | value only |
| `LIST_DISTINCT ... RANK` with candidates | ranking | ranking | ranking |

"Value only": allowed inside a `WHERE` or `ASSUMING`, where the client computes it; refused as the target, since no model predicts a time or free text.
A `WHERE` inside the target's aggregation counts as a condition.

`MIN` and `MAX` of a column that is not numerical pick the row with the least or greatest value, the way `FIRST` and `LAST` pick by time.
The client picks from the rows it read, in the value's own order (text by its bytes), so a database's collation never changes the answer.

## Where

- `sdm-pql` `validator/model.rs`: the target is checked for what a model predicts, a condition for what the client computes.
- `sdm-core` `materialize.rs`: `MIN` and `MAX` of a column that is not numerical pick a row; `COUNT` of a column reads only whether each row holds a value.
- `sdm-engine` `labels.rs`: `Groups::edges` picks by time or by value.

## Invariants

- The label task comes from the table, nowhere else.
- One label per example, the same on every source.

## Tests

One table of cases, each label checked against pandas on frames, DuckDB, Postgres, SQLite and four custom Sources (two like a non-SQL source): `COUNT` of text, `MIN` and `MAX` of a category with mixed case, `MAX` of an ID number, `MIN` of a time as the target (refused); `MAX` of a category, `COUNT` of text and `MIN` of a time inside a `WHERE`; a ranking of a category with candidates.

## Not here

A time as an ID and durations read as seconds are their own changes; an aggregation inside an aggregation's `WHERE` is B17.
