# Context rows cut at the anchor on every step (B36)

## Problem

The context walk cut rows at each example's anchor only on a step down (a table's rows that refer to a row).
A step up, looking up the row a foreign key refers to, read the parent whatever its time.
So `FOR EACH products` walked products to order items, then up to their orders, and sent orders placed after the anchor.
In-memory tables already cut them; every other source did not.

## Rule

- One rule for a step up and a step down, on a table with a time: a row is kept for an example only when its time is set and not after that example's anchor.
- So a parent with a null time is left out, and with a missing anchor no row of a timed table is kept, as a step down's window already holds none.
- A table with no time column is read as before.
- The cut is made by the client on the rows a lookup returns, so it is the same on every source and needs no new Source request.

## Where it lives

- `sdm-core/src/subgraph.rs`: the step up drops a looked-up row whose time is after its example's anchor.

## Not in this change (rest of B36, part S5)

A table with no time reached from another with no time (order items reached from products) is still read whole; this is the larger leak.
Reviewed rule for it:
- Each table has an "exists at" bound: its own or declared time; otherwise the latest time of its nearest timed ancestors via up links, through untimed tables; null if any of those is null; none if it has no timed ancestor.
- Every step keeps a row only if its bound is set and not after the anchor; a row with no bound is kept.
- The bound is a filter, never a clock: labels and neighbour order still use the time column.
- It is one hidden derived column, built like other derived times, pushed into the request before the per-row limit.

## Tests

`tests/test_context_time_cut.py`: no order in any context or prediction example is dated after that example's anchor, on frames, DuckDB, Postgres, SQLite, a plain Source and a partner-like Source.
