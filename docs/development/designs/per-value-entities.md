# Per-value entities

Status: approved; implemented. List columns are refused (owner decision, 1 Dec).
The built-in SQL kit's capability and the grouped and masked relations are carried in the contract (80), not `serde(skip)`: every built-in source reaches the core through its host's source bridge, which passes them to the kit privately; a host's public `Capabilities` and `Relation` hold neither.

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
   - Only the built-in SQL kit declares the internal capability `grouped_relations`, a field of `sdm-contract`'s `ProviderCapabilities` (`data.rs:1385`) that is never serialised (`serde(skip)`); a host cannot declare it, as it is not on the wire and not in the Python or Java `Capabilities` mapping, and the bridges build it as `false`.
   - The core never sends `group` to a host `Source`: the host bridges drop unknown fields (`_rust/host_providers.py:384-396`, `HostProviders.java:544`), so such a `Source` would read the raw table; the bridge serialiser refuses a grouped relation as an internal error, as a guard.
   - Every other `Source`, including a built-in wrapped as a host `Source`, gets the `Scan` fallback: the core scans `c`, the time column and the member-filter columns, and builds `V` with the engine's grouping, so there are two implementations, not three.
   - Contract and validated-query format versions bump; both are internal.
4. **The value-to-member hop** is a `Neighbors` read on `T` keyed by `c` (`data.rs:996`), not on the grouped relation.
   - `T` is read there as a derived relation whose `c` is `CASE WHEN <member filter> THEN c END`, so a failing row holds null, links to no value, and the graph and the labels see the same members.
   - A host `Source` that declares `derived_relations` (`data.rs:1432`) reads it like any derived relation; one that does not gets the `Scan` fallback, which applies the filter in memory.
5. **Labels** follow the carried route with no new machinery: the first middle step walks down the same hop, unwindowed.
6. **Hops.** The model's hop count rises by one for a value entity, so `T`'s neighbourhood is as deep as for `FOR EACH T.pk`.
   - The value link does not count toward the route cap (`MOST_LINKS = 6`, `join.rs:23`), so a route may have 7 links when the value link is its last.
   - The model's `num_hops` cap of 6 holds: at 6 the value hop is taken from it, so `T`'s neighbourhood is one hop shallower, with a warning.
   - An explicit `num_neighbors` list gets its first entry repeated in front for the value hop; at 6 hops its last entry is dropped so its length stays `num_hops`, with a warning naming both.
7. **Issue 5.** A link `A.x -> B.y`, where `y` is not `B`'s primary key, becomes two links to one value table: `A.x -> V(B.y)` and `B.y -> V(B.y)`.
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
A condition that mixes both kinds in one `OR` or `NOT` (`segment = 'retail' OR COUNT(...) > 3`) is not refused: its member terms are lifted to "some member row holds it" at value level, the whole condition filters values, no member filter applies, and a warning names that reading.

**One draw, every path.** A sample of values is the same in every dialect and in the engine and `Scan` fallback (which today shuffles, `fallback.rs:35-38`).
- Each value gets its rank `r`, `ROW_NUMBER() OVER (ORDER BY value)` under binary collation, the order the engine's row format also gives.
- The draw orders by the registered seeded integer hash of `r` (RS-2, `seeded_hash`: a cubic polynomial modulo 2**31 - 1), then by `r`, and keeps the first `n`.
- It is plain integer arithmetic, so SQL and the engine compute it identically, it is stable across versions (no DuckDB `hash`), and it fits SQLite's integer-only `seeded_hash` (`sqlite.rs:521-528`).
- The draw is seeded for every grouped relation, so its determinism is declared per relation: Snowflake, which declares `Unseeded` for tables (`snowflake.rs:124`), draws values repeatably.
- Where a dialect cannot order values exactly as the engine does (for example `NaN` on SQLite, which stores it as null), the cross-path test uses only samples that take every value, and the docs say so.

**Per-dialect plan.** Every dialect renders the grouped relation as one `GROUP BY` subquery under binary collation, an issue-5 table over a `UNION ALL` of both columns, and the draw above.
- DuckDB and Postgres: the draw replaces `USING SAMPLE` and `setseed` with `random` for grouped relations.
- SQLite: the grouped subquery has no `rowid` (`sqlite.rs:181-199, 331-349, 390`); the value is its unique key, so no `rowid` is added and `Lookup` joins plainly, as for `SEED_KEY_UNIQUE`.
- Snowflake: replaces the unseeded `SAMPLE` of a subquery (`snowflake.rs:334-350`).
- Databricks: replaces `TABLESAMPLE`, which it refuses on a subquery (`databricks.rs:254, 347-349`).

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
- **`-0.0`, `0.0` and `NaN`:** `-0.0` and `0.0` are one value, shown as `0.0`, and all `NaN`s one value, in every dialect and in memory, as the fallback already writes them alike.
- **Nulls:** not a value; such rows reach no entity, and the warning counts them.
- **Empty string:** a value of its own (a source that stores it as null, such as Oracle, follows its own rule).
- **Near-unique column, float, timestamp or boolean:** allowed; when the median group holds one row, the warning names `T`'s primary key as the alternative.
- **Column that is a link:** the referenced rows are the entity (`ambiguous-links.md`), never a value table.
- **Precedence:** `sdm-pql` resolves `FOR EACH T.c` once, before route enumeration: primary key first, then a single-column foreign key, then a value table, which also covers a link to a non-unique column (`ambiguous-links.md`, Decision 1).
- **List column (owner decision, 1 Dec):** refused. The schema leaves list columns out, and keeping them would change every schema.
  The refusal says the column holds a list and was left out, and suggests a table of its elements, one row each, linked to the table.
  Any query naming a left-out column gets this reason, not "does not exist".
- **Explicit `indices` naming absent values (owner preference, pending final confirmation):** refused, as an absent primary key is today (`NotInTable`), naming each value and any present value it matches after case and space folding; a value with no rows has no node and no context, so there is no answer to give.
- **Internal columns:** `__kumo_values_*`, `__kumo_rows` and `__kumo_first` never appear in outputs or explanations; results and explanations show the value under the column's own name and `V` as "values of `T.c`".
- **`Scan` fallback cost:** it reads the needed columns of every row of `T`; the explanation says so, and names the built-in SQL source as the way to push the grouping down.
- **Skewed groups:** label walks for a huge group move all its member keys, so the chain design's pushed-down join lands with this change, not later.
- **`T` is a semantic-model relation:** the grouped relation wraps the derived relation as its subquery source; with a host `Source`, the `Scan` fallback applies.
- **Targets through `T` (transactions -> customers -> city):** the route ends with the `V` link and composes with the carried route and its tie rules.

## Not doing

- Folding case or whitespace, splitting a value by another column, value history, or a per-request option to name the grouping or turn the count off.

## Tests

Python `test_per_value_entities.py` and Java `PerValueEntitiesTest.java`, the same cases:
- sales per `customers.city` through `transactions`: one prediction per non-null city, labels equal a direct `groupby`;
- `COUNT(orders.*)` per `orders.status` and per `orders.city`; a link column as the entity gives the referenced table;
- nulls counted, the empty string a value, case variants warned, `-0.0`, `0.0` and `NaN` grouped; float, timestamp and boolean columns; a list column refused with its reason; absent `indices` refused with the near match;
- a member `WHERE` with `OR` and `NOT`, an entity `WHERE`, and a mixed condition lifted with a warning; labels equal a direct computation;
- `__kumo_rows` leaves out rows after the earliest anchor; internal columns absent from outputs and explanations;
- issue 5: a value only in `A` labelled 0, a keyless `B`, early `A` rows linked, and the warning;
- a custom host `Source` and a wrapped built-in both take the `Scan` fallback and match the built-in result;
- `num_hops` 6, an explicit `num_neighbors` list, and a 7-link route ending in a value link;
- a host `Source` with and without `derived_relations` gives the same members as the built-in path;
- 1M-row base table on DuckDB within the label budget; a value table through the in-process model and a local NIM.

Per dialect, in `sdm-sql` and `sdm-testkit`, for DuckDB, SQLite, Postgres, Snowflake and Databricks:
- the rendered grouped relation and draw, snapshot-tested;
- the same seed draws the same values twice and the same values as the engine and `Scan` fallback, and `Lookup`, `KeyCounts` and `Neighbors` equal the in-memory table;
- a case-insensitive column (Snowflake, Databricks, SQLite `NOCASE`) keeps case variants apart;
- live runs on DuckDB, SQLite and Postgres every build, and on Snowflake and Databricks where access exists; end to end on AdventureWorks: line sales per `addresses.City`, matching a direct computation.

## Third review (approved), notes folded in

Every read of `T.c` uses the derived relation, not only the value-to-member hop, so no path links a failing member to a value.
The rank is taken after the member filter and the value-part `WHERE`, on every path, so SQL and the fallback number the same value set.
Per-relation determinism is an internal flag beside the `serde(skip)` capability, since `ProviderCapabilities.sampling` is one value per provider.
The comment on `MOST_LINKS` changes with the value-link exemption.
Known order mismatches, which change only which values are sampled, never labels: SQLite columns mixing storage classes, Postgres databases not in UTF-8, and timestamps finer than microseconds on Snowflake or Databricks.
