# One clock per window (`window_on`)

Superseded: `window_on` is removed.
`ON` in the window names the date it counts by, as in `COUNT(sales.*, 0, 30, days ON sales.shipped_at)`, including a date on a linked table or a table on the route.
`time_columns` takes several dates of one table as a list, and no longer reads a dotted path through a link.
See [the date a window counts by](../../reference/queries.md#the-date-a-window-counts-by).

Owner decision D2, 4 Dec.

## Problem

A window like `(0, 30, days)` needs a time for each row it counts.
Today that time is always the target table's own time column.
So "top categories per customer" is refused: products have no purchase time.
And if products have `created_at`, the query answers with the wrong clock (B40).

## Rule

- The clock is the time of one table on the query's path from the entity to the target. The entity's own table never counts.
- A table's time is its own time column, or the one set in `time_columns`. A time read through a link is the same clock as the table it reads.
- Exactly one such table: its time is the clock. None or several: refused, listing them.
- `window_on='orders'` picks one. A table not on the path, or the entity's table, is refused.
- Each (example, target row) pair counts once, if any event linking them has its clock in the window.
- Nothing is guessed. Every table keeps its own time for hiding future rows (B36).

How it is counted: the window counts event rows. These are the target's rows when the path reaches the target going down; otherwise the rows of the last table the path reaches going down (for categories: order items). The clock is read on them by going up. If the picked clock is not reached by going up from them (only on paths with two or more turns), the query is refused, listing the candidates.

## Where the code goes

- `sdm-plan/src/clock.rs`: the rule. Pure: reads only the schema and the path.
- `sdm-contract`: `Clock` on the plan; `window_on` travels with the query, beside `via` (`Question`); refusal codes `PQL_TIME_WINDOW_SEVERAL_CLOCKS` and `PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE` (none at all keeps `PQL_TIME_TABLE_HAS_NO_TIME_COLUMN`).
- `sdm-pql`: no longer refuses a target table with no time. It can't see paths; the plan decides.
- `sdm-core/src/pql.rs`: finds each target window's clock and counts the aggregation on the counted rows, reading the target's columns up.
- `sdm-core/src/materialize/clock.rs`: for one run, gives the counted table the clock as its time, written like `time_columns` (`order_id.order_date`). From there it is read as any such time: in SQL where the source can, in memory otherwise. Frames get a per-run graph with that time. The caller's schema is not changed.
- Python `PredictiveQuery(query, data, *, window_on=None)`; Java `PredictiveQuery.parse(text).windowOn("orders")`. They only pass it on.

## Limits for now

- Counting another table's rows keeps each target row once for `COUNT(*)`, `COUNT_DISTINCT`, `MIN`, `MAX`, `FIRST`, `LAST` and `LIST_DISTINCT`. `SUM`, `AVG` and `COUNT(column)` that way are refused, with what to write instead.
- `window_on` naming another time for rows that have their own (reviews by their order's date) is refused. Giving them that time for the run would also move them in the context, which would leak.

## Tests

Labels checked against pandas, on frames, DuckDB, Postgres, SQLite and two custom Sources.

- Categories per customer, only orders timed: uses order date.
- Same, products also timed: refused; `window_on` picks either.
- `window_on` naming the only candidate: same labels as without it.
- Order items with `time_columns={'order_items': 'order_id.order_date'}` and orders timed: one clock, answers.
- An untimed bridge (order promotions) timed by orders: answers.
- Order items per customer: order date.
- Reviews of orders, both timed: refused; `window_on='reviews'` answers; `window_on='orders'` is refused for now (see Limits).
- Nothing timed, `window_on` off the path, or `window_on` the entity's table: refused with the candidates.
- Target table timed and alone: same as today.
- Java `windowOn` gives the same labels as Python.
