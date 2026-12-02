# sdm-plan

A checked query's plan (`sdm_contract::plan`): what `FOR EACH T.c` names, the tables of a column's values the query is answered with, and every route of links by which one table's rows reach another's, in the order the rules that need no data put them (`docs/development/designs/routes-in-any-direction.md`).
Entry point: `Planner` (`lib.rs`), built from the schema's folded graph and the query's entity column.
Only `sdm-core` depends on it: the PQL adapter (`sdm-core/src/pql.rs`) builds a `Planner` for each query it resolves.
It reads no rows, writes no SQL and never names the parser.
Must not hold: a dependency on `sdm-pql`, `sdm-data`, `sdm-sql` or `sdm-engine`, any read of data, or SQL.

```text
used by:     sdm-core
     |
sdm-plan
     |
depends on:  sdm-contract (sdm-schema allowed)
```
