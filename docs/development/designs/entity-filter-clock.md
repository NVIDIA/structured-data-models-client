# Which rows an entity filter counts

Status: draft, not built (pending item B27).

## Problem

An entity filter on a table many of whose rows one entity reaches is read as "some row up to the anchor meets it" (owner decision D5).
The count runs on one table, and only that table's rows are cut at the anchor.
Today that table is the filter's own table when it has a time, else the table the route turns at when that one has a time, else the filter's own table read whole.
So `FOR EACH customers WHERE promotions.discount > 0.1`, through `customers <- sales -> products <- promotions`, counts `promotions` rows, which have no time.
The path from them to the customer passes `sales` with no cut, so a customer qualifies at an anchor because of a sale made after it.

## Rule

1. The count runs on the first table with a time that the path reaches going down from the entity: the events the entity owns (here `sales`).
2. A column of a table further along the path is read from those rows: one value where the rest of the path reaches one row, else "some reached row meets it" (`one-row-links.md`).
3. Only where no table on the path has a time is the filter's own table counted read as it is now, as today.
4. The planner makes this choice once from the schema; the validator, its warning and the core all read it.

## Where each part lives

- `sdm-plan`: picks the counted table for each many-row reference of the entity filter (the plan's reference holds it).
- `sdm-pql` (`validator/join.rs`): the warning's `COUNT(<counted>.* WHERE ...)` names that table.
- `sdm-core`: counts on that table; the condition is read on its rows with the reader of `one-row-links.md`.

## Invariants

- No row dated after the anchor decides whether an entity is an example at that anchor.

## Tests

On frames, DuckDB, Postgres, SQLite, `custom` and `partner`, each example set checked against pandas:
- The repro: a customer whose only sale of the promoted product is after the anchor is not chosen at that anchor.
- A direct child with a time (`orders.status = 'paid'`) is counted as before.
- A chain (`order_items.kind = 'x'`, items untimed under timed orders) counts orders with some x item up to the anchor.
