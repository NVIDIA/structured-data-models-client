# Per-value entities

Status: proposed, not implemented; revised after an independent review.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another.
Refuse only when there is no answer at all.

## Problem

`PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city` is refused, because `FOR EACH` must name a primary key (`sdm-pql/src/validator/predictive_query.rs`).
Users want one prediction per distinct value of an ordinary column, and their schemas cannot be reshaped.
Issue 5 is the same gap from the other side: a link that points at a column that is not unique, or at a table with no primary key, is refused (`sdm-schema` `joins`, `NotTheKey`).
The model sees only a subgraph rooted at one seed node plus precomputed labels, samples at most 64 neighbours per hop, and gets no degree signal.

## Decision

No public API change in Python or Java: no new grammar, options, error types, capabilities, `Relation` fields or user-visible tables.

1. **A value table.** `FOR EACH T.c`, where `c` is neither `T`'s primary key nor a link column, makes the entity a value table `V(T.c)` added to the graph.
   - One row per distinct non-null value of `c` among member rows; the value is its key, typed as `c`.
   - `__kumo_rows`, a numeric feature: member rows holding the value whose time is at or before the request's earliest anchor (all of them when `T` has no time column); it is the size signal the model lacks, never counts a row the model may not see, and means `V` never has zero features.
   - `__kumo_first`, its time column: the earliest time of a member row holding the value, when `T` has a time column.
   - A link `T.c -> V.value`, an ordinary child-to-parent link, so route enumeration, the carried route (`aggregation-along-a-chain.md`) and the tie rules see it like any other.
   - Named `__kumo_values_` plus the hex of `table` and `column`, like `folded_name`.
2. **Ownership.** `sdm-pql` writes each value table, its key, features and links into the validated query, before route enumeration, so the chain design's routes see the virtual links.
   - `sdm-core`, `sdm-engine` and `sdm-sql` only read them; none adds a table or link of its own.
   - Issue 5 is the schema-level case: `sdm-schema` marks a link to a repeated column as a link to a value instead of refusing it, and `sdm-pql` turns each marked link the request touches into the same per-request value table.
   - One value table per `(table, column)` per request: a `FOR EACH B.y` and an issue-5 link to `B.y` share one table.
3. **One definition, three ways to build it.**
   - In memory: `sdm-engine` groups the frame once per request and adds the edges.
   - Built-in SQL sources: `V` is an internal grouped relation (a `group` part of the Rust contract's relation: the value columns, time column, anchor cut-off and member filter), rendered by `sdm-sql` as one `GROUP BY` subquery, so `SampleEntities`, `Lookup`, `KeyCounts` and `Neighbors` work on it unchanged.
   - Only the built-in SQL kit declares the internal capability `grouped_relations` (in `sdm-core`'s provider profile, never in Python or Java `Capabilities`).
   - The core never sends `group` to a host `Source`: the host bridges drop unknown fields (`_rust/host_providers.py:384-396`, `HostProviders.java:544`), so such a `Source` would read the raw table; the bridge serialiser refuses a grouped relation as an internal error, as a guard.
   - Every other `Source`, including a built-in wrapped as a host `Source`, gets the `Scan` fallback: the core scans `c`, the time column and the member-filter columns, and builds `V` with the engine's grouping, so there are two implementations, not three.
   - Contract and validated-query format versions bump; both are internal.
4. **Labels** follow the carried route with no new machinery: the first middle step walks down from the values to `T`'s member rows, unwindowed.
5. **The model's hop count rises by one** for a value entity, so `T`'s neighbourhood is as deep as for `FOR EACH T.pk`.
6. **Issue 5.** A link `A.x -> B.y`, where `y` is not `B`'s primary key, becomes two links to one value table: `A.x -> V(B.y)` and `B.y -> V(B.y)`.
   - `V(B.y)` holds the union of the distinct values of `A.x` and `B.y`, so an `A` row whose value no `B` row holds still links to a value, with `__kumo_rows` 0, and gets 0 from an aggregate over `B` instead of no label; without the union it would dangle and bias the context.
   - `V(B.y)` has no time column: `__kumo_first` from `B` alone would hide `A` rows, and their edges, older than the first `B` row; time safety comes from each row's own time and the anchor-cut count.
   - No fan-out double counting, no arbitrary pick of one `B` row, and the model sees every `B` row sharing the value two hops away.
   - Aggregating `B` for `FOR EACH A.pk` is a shared-parent route (stage two of the chain design), so labels need nothing more.
   - A keyless `B` whose referenced column is unique is still keyed by it (`key_by_reference`); only a repeated one becomes a value table.
   - Always warns, naming the link and the value table.

**`WHERE`, one reading.**
The condition splits into its value part and its member part.
The value part holds every condition on the value itself or on an aggregation along a route, and filters which values are predicted, as an entity filter does today.
The member part holds every condition on other columns of `T`, whatever its `AND`, `OR` or `NOT` shape, and filters which member rows count towards each value.
`sdm-pql` stores the member part as one typed filter in the value table, and `Neighbors` and `Lookup`, which take no filters, see it only through the grouped relation.
The model graph matches it: the link `T.c -> V` is drawn from `c` where the member filter holds and from null elsewhere, so only passing members are linked, and `V`'s rows, `__kumo_rows`, `__kumo_first` and the labels use the same rows.
A single condition that mixes both kinds (`segment = 'retail' OR COUNT(...) > 3`) is refused, as no reading is both a row and a value condition.

**Per-dialect plan.** Every dialect samples a grouped relation the same way: the values in order of a seeded hash of the value, the first `n`, so the seed is always honoured.
- DuckDB: `GROUP BY` subquery; the draw orders by `hash(seed, value)`.
- SQLite: the grouped subquery has no `rowid` (`sqlite.rs:181-199, 331-349, 390`); the value is its unique key, so no `rowid` is added, `Lookup` joins plainly as for `SEED_KEY_UNIQUE`, and the draw orders by the dialect's seeded hash of the value.
- Postgres: `GROUP BY` subquery; the draw orders by `md5` of seed and value, not `setseed` and `random`.
- Snowflake: a subquery's `SAMPLE` takes no seed (`snowflake.rs:334-350`), so the draw orders by `HASH(seed, value)` instead.
- Databricks: `TABLESAMPLE` on a subquery is refused (`databricks.rs:254, 347-349`), so the draw orders by `xxhash64(seed, value)` instead.
- Grouping uses a binary collation in each dialect (P2 below), and an issue-5 table groups a `UNION ALL` of both columns.

**Alternatives.**
(a) Grouped labels with no new node: any base row chosen as seed shows one customer's neighbourhood, not the city's; rejected.
(b) Predicting per base row and summing: measured badly wrong for totals, and costs one prediction per member; rejected.
(c) A new `SampleDistinct` request: serves only sampling, so `Lookup`, `KeyCounts` and explanations would each need special cases; rejected.
(d) A public `group` field or capability: hosts would have to implement grouping, and old hosts silently drop it; rejected.
(e) Writing a real table or view into the warehouse: needs write access customers do not grant; rejected.

## Edge cases

- **Values that change over time:** membership is a row's current value at every anchor, and the warning says so plainly: "`customers.city` is read as it is now, so a customer who moved counts toward the new city at every past date; use a column of `orders` to keep each order's own city."
- **One value, several meanings (Paris, France and Paris, Texas):** grouped by exact value; the docs show a calculated column joining country and city.
- **Case-insensitive collations:** grouping and lookup use each dialect's binary collation, so `Paris` and `paris` stay apart everywhere and match memory; values that differ only by case or surrounding spaces are named in a warning.
- **`-0.0`, `0.0` and `NaN`:** `-0.0` and `0.0` are one value (SQL equality), and all `NaN`s one value, in every dialect and in memory.
- **Nulls:** not a value; such rows reach no entity, and the warning counts them.
- **Empty string:** a value of its own (a source that stores it as null, such as Oracle, follows its own rule).
- **Near-unique column, float or timestamp:** allowed; when the median group holds one row, the warning names `T`'s primary key as the alternative.
- **Boolean:** two values; context comes from several anchors per value.
- **Column that is a link:** the referenced rows are the entity (`ambiguous-links.md`), never a value table.
- **List column (owner preference, pending final confirmation):** a row counts toward each of its elements, with a warning; an answer exists and is the usual meaning of a tag list, so refusing would break the principle.
- **Explicit `indices` naming absent values (owner preference, pending final confirmation):** refused, as an absent primary key is today (`NotInTable`), naming each value and any present value it matches after case and space folding; a value with no rows has no node and no context, so there is no answer to give.
- **`num_hops` at 6, the cap:** the value hop is taken from the cap, so `T`'s neighbourhood is one hop shallower, with a warning; the cap is never exceeded.
- **Explicit `num_neighbors` list:** the list's first entry is repeated for the value-to-member hop, with a warning naming it.
- **Internal columns:** `__kumo_values_*`, `__kumo_rows` and `__kumo_first` never appear in outputs or explanations; results and explanations show the value under the column's own name and `V` as "values of `T.c`".
- **`Scan` fallback cost:** it reads the needed columns of every row of `T`; the explanation says so, and names the built-in SQL source as the way to push the grouping down.
- **Skewed groups:** label walks for a huge group move all its member keys, so the chain design's pushed-down join lands with this change, not later.
- **`T` is a semantic-model relation:** the grouped relation wraps the derived relation as its subquery source; with a host `Source`, the `Scan` fallback applies.
- **Targets through `T` (transactions -> customers -> city):** the route ends with the `V` link and composes with the carried route and its tie rules.

## Not doing

- Folding case or whitespace, or splitting a value by another column.
- Value history (slowly changing dimensions); the current value is the only one read.
- A per-request option to name the grouping or turn the count off.

## Tests

Python `test_per_value_entities.py` and Java `PerValueEntitiesTest.java`, the same cases:
- sales per `customers.city` through `transactions`: one prediction per non-null city, labels equal a direct `groupby`;
- `COUNT(orders.*)` per `orders.status` and per `orders.city`; a link column as the entity gives the referenced table;
- nulls counted, the empty string a value, case variants warned, `-0.0`, `0.0` and `NaN` grouped;
- float, timestamp, boolean and list columns; absent `indices` refused with the near match;
- a member `WHERE` with `OR` and `NOT`, an entity `WHERE`, and a mixed condition refused; labels equal a direct computation;
- `__kumo_rows` leaves out rows after the earliest anchor; internal columns absent from outputs and explanations;
- issue 5: a value only in `A` labelled 0, a keyless `B`, early `A` rows linked, and the warning;
- a custom host `Source` and a wrapped built-in both take the `Scan` fallback and match the built-in result;
- `num_hops` 6 and an explicit `num_neighbors` list warn as above;
- 1M-row base table on DuckDB within the label budget; a value table through the in-process model and a local NIM.

Per dialect, in `sdm-sql` and `sdm-testkit`, for DuckDB, SQLite, Postgres, Snowflake and Databricks:
- the rendered grouped relation and draw, snapshot-tested;
- the same seed draws the same values twice, and `Lookup`, `KeyCounts` and `Neighbors` on the grouped relation equal the in-memory table;
- a case-insensitive column (Snowflake, Databricks, SQLite `NOCASE`) keeps case variants apart;
- live runs on DuckDB, SQLite and Postgres every build, and on Snowflake and Databricks where access exists;
- end to end on AdventureWorks: line sales per `addresses.City`, matching a direct computation.
