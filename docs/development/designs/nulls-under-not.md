# Nulls under NOT follow SQL

Status: draft, not built (pending item B14; decided: nulls follow SQL per row).

## Problem

`NOT orders.channel = 'web'` kept an order with no channel, while `orders.channel != 'web'` dropped it.
The two spell the same condition, and SQL drops the row in both.

## Rule

Each row's condition has three answers, as in SQL: true, false or unknown.

- A comparison with a missing value is unknown.
- `NOT` of unknown is unknown.
- `AND` is false when either side is false, `OR` is true when either side is true; otherwise unknown wins over true or false.
- `IS NULL` and `IS NOT NULL` are never unknown.
- A filter keeps a row only when its condition is true.

A "some row" or "no row" test over a table with many rows per entity stays a plain yes or no: the entity has such a row or it does not.

## Where the fix lives

The label code in `sdm-engine` (`labels::truth`), which every source's filters go through, now tracks which rows are known.
The two places that push a negated condition to a source (`pushdown.rs`, `materialize/values.rs`) no longer add "or the column is null", so a pushed filter keeps exactly the rows the labels keep.
A logical target still labels only the rows that have every value it tests, as before.

## Tests

On frames, DuckDB, Postgres, SQLite and two custom Sources, labels checked against pandas:
`COUNT(orders.* WHERE NOT channel = 'web')` equals `COUNT(orders.* WHERE channel != 'web')`, and neither counts an order with no channel;
`NOT (channel = 'web' AND amount > 10)` keeps a row with no channel and amount 5 (false AND unknown is false);
an entity filter `NOT stores.city = 'Paris'` drops a customer whose store has no city;
`channel IS NULL` and `NOT channel IS NULL` keep the null rows and the others.
