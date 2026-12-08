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

## Current limitation

Undated tables keep their existing behavior. Automatic inheritance of parent dates is deferred. Configure their time columns explicitly when historical availability matters.

## Tests

`tests/test_context_time_cut.py`: no order in any context or prediction example is dated after that example's anchor, on frames, DuckDB, Postgres, SQLite, a plain Source and a partner-like Source.
