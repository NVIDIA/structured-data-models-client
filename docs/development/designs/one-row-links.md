# One row through a link down

Since then, a column that many rows hold, in an aggregation's filter or in the entity filter, is refused, and the message gives the count to write in its place; rule 3 no longer holds.
A link to a column that is not its table's key needs that column declared unique (B22).

Pending items B21 and B22.

## Problem

A filter can read a column of another table along a path.
Until now any step down a link counted as "many rows", so such a filter was refused inside an aggregation.
Two common cases were wrong:
- B21: a one-to-one table, like `customer_details`, whose key is also its link to `customers`.
  Each customer has at most one details row, so `customer_details.tier` has one value.
- B22: a link to a column that is not its table's key, like `sales.product_code` to `products.product_code`.
  The schema does not know `product_code` is unique, so a sale may reach several products.

## Rule

1. A step reaches at most one row when it goes up a link, or down a link whose child columns are the child's whole key (a one-to-one table; a key of several columns is folded into one column first).
2. A path whose steps all reach at most one row reads one value (`Use::Read`), in a target, an entity filter or an aggregation's filter.
3. Any other path may reach many rows.
   Inside an aggregation's filter it holds where some reached row meets it (SQL `EXISTS`, owner decision B2).
   Comparisons of one such table side by side in one `AND` are met by one row together; any other repeat (under `NOT`, or across `AND` and `OR`) is refused (`PQL_JOIN_REPEATED_TABLE_NEEDS_COUNT`), as in the entity filter.
   The graph does not carry declared unique keys and needs none: when the column is unique, this is the same answer as one value.
4. The rows reached are read as they are now, as a column read up links always was (which rows a filter reads in time is pending item B20).

## Where each part lives

- `sdm-contract` (`plan.rs`): `PathStep::keyed`; `Use::of` reads it.
- `sdm-plan` (`search.rs`): sets `keyed` from the table keys when it builds a path.
  Path choice is unchanged; a path through a one-to-one table now ranks as one value, still one path per (table, entity).
- `sdm-pql` (`validator/join.rs`): a many-row column in an aggregation's filter is answered as "some row", not refused; repeats are refused as in the entity filter.
- `sdm-core` (`materialize.rs`): a keyed step down joins on the parent's key; a "some row" test is a boolean column of the aggregated rows, read by walking the path (one read per step, a table of values costing none) and testing the reached rows with the engine's own filter.
  Every source answers the same requests; nothing is pushed down for it.
- `sdm-core` (`label_query.rs`): a static target read along a path takes the type of the column it reaches.
- Python and Java: no change.

## Invariants

- A filter reads one value only when no row can reach two rows along its path.
- The answer never depends on the data happening to be unique.

## Tests

`tests/test_one_row_links.py`, each label checked against pandas, on frames, DuckDB, Postgres, SQLite, `custom` (a plain describe-and-scan Source) and `partner` (a non-SQL-like Source: shuffled small batches, filters it declares but does not apply).
- `SUM(sales.amount WHERE customer_details.tier = 'gold')`: one value per sale.
- `SUM(sales.amount WHERE products.color = 'red')` through `product_code`: some product with that code is red.
- `WHERE customer_details.tier = 'gold'` as the entity filter, and `PREDICT customer_details.tier` as a static target; customers with no details row fail the filter and give no example.
- `products.color = 'red' AND products.color = 'blue'`: no one product is both, so nothing is kept.
- `products.color = 'red' AND NOT products.color = 'blue'`: refused.
