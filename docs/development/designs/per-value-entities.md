# Per-value entities

Status: proposed, not implemented.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another.
Refuse only when there is no answer at all.

## Problem

`PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city` is refused, because `FOR EACH` must name a primary key (`sdm-pql/src/validator/predictive_query.rs`).
Users want one prediction per distinct value of an ordinary column, and their schemas cannot be reshaped.
Issue 5 is the same gap from the other side: a link that points at a column that is not unique, or at a table with no primary key, is refused (`sdm-schema` `joins`, `NotTheKey`).
The model sees only a subgraph rooted at one seed node plus precomputed labels, samples at most 64 neighbours per hop, and gets no degree signal.

## Decision

No public API change in Python or Java: no new grammar, options, error types or user-visible tables.

1. **A value table.** `FOR EACH T.c`, where `c` is neither `T`'s primary key nor a link column, makes the entity a value table `V(T.c)` that the client adds to the graph.
   - One row per distinct non-null value of `c`; the value is its key, typed as `c`.
   - `__kumo_rows`, a numeric feature: the rows of `T` holding the value whose time is at or before the request's earliest anchor (all rows when `T` has no time column). It gives the model the size signal it lacks, never counts a row the model may not see, and means `V` never has zero features.
   - `__kumo_first`, its time column: the earliest time of a row holding the value, when `T` has a time column, so a value does not exist before it first appears.
   - A link `T.c -> V.value`. It is an ordinary child-to-parent link, so route enumeration, the carried route (`aggregation-along-a-chain.md`) and the tie rules see it like any other.
   - Named `__kumo_values_` plus the hex of `table` and `column`, like `folded_name`; results show the value under the column's own name.
2. **One representation for both paths.**
   - In memory: `sdm-engine` builds `V` as a frame, grouped once per request, and adds the edge.
   - Warehouse: `V` is a grouped derived `Relation` (a new optional `group` field: column, time column, anchor cut-off), rendered by `sdm-sql` as one `GROUP BY` subquery. Every existing request then works on it unchanged: `SampleEntities` draws values, `Lookup` reads given values, `KeyCounts` measures coverage, and `Neighbors` on `T` keyed by `c` walks down.
   - A provider that does not render grouped relations gets the same table built in the core from a `Scan` of `c` and its time column.
   - Contract and validated-query format versions bump; both are internal.
3. **Labels** follow the carried route with no new machinery: the first middle step walks down from the values to `T`'s rows, unwindowed.
4. **The model's hop count rises by one** for a value entity (within the model's maximum), so `T`'s neighbourhood is as deep as for `FOR EACH T.pk`.
5. **Issue 5.** A link `A.x -> B.y`, where `y` is not `B`'s primary key, becomes two links to one value table: `A.x -> V(B.y)` and `B.y -> V(B.y)`.
   - No fan-out double counting, no arbitrary pick of one `B` row, and the model sees every `B` row sharing the value two hops away.
   - Aggregating `B` for `FOR EACH A.pk` is then a shared-parent route (stage two of `aggregation-along-a-chain.md`), so labels need nothing more.
   - A keyless `B` whose referenced column is unique is still keyed by it (`key_by_reference`); only a repeated one now becomes a value table instead of a refusal.
   - Always warns, naming the link and the value table.

**Alternatives.**
(a) Grouped labels with no new node: the model needs one seed node per example, and any base row chosen as seed shows one customer's neighbourhood, not the city's, so it is rejected.
(b) Predicting per base row and summing: measured badly wrong for totals, costs one prediction per member, and adds up per-row errors, so it is rejected.
(c) A new `SampleDistinct` request (the earlier note): it serves only sampling, so `Lookup`, `KeyCounts` and explanations of `V` would each need special cases; the grouped relation reuses all four existing requests, so it is rejected in favour of 2.
(d) Writing a real table or view into the warehouse: needs write access the integrator's customers do not grant, so it is rejected.

## Edge cases

- **Values that change over time:** membership is the row's current value at every anchor, as every dimension column is read today; the warning says so, and suggests a fact-table column (`FOR EACH orders.city`) where one exists, since each order keeps the value it had.
- **One value, several meanings (Paris, France and Paris, Texas):** grouped by exact value only; not detectable; the docs show a calculated SQL column joining country and city as the way to split them.
- **Case and whitespace:** exact match, no folding, so warehouse and memory agree under any collation; values in hand that differ only by case or surrounding spaces are named in a warning.
- **Nulls:** not a value; such rows reach no entity, and the warning counts them.
- **Empty string:** a value of its own (a source that stores it as null, such as Oracle, follows its own rule).
- **Near-unique column:** allowed; when the median group holds one row, the warning says predictions are per row in practice and names `T`'s primary key as the alternative.
- **Skewed groups:** `__kumo_rows` carries the size; label walks for a huge group move all its member keys, so the 1M-row scale test below bounds it, and the chain design's pushed-down join lands in this change if it fails.
- **Column on a dimension table (`customers.city`):** as above, with the time-varying caveat.
- **Column on a fact table (`orders.city`, `orders.status`):** same mechanism; `__kumo_first` and the anchor cut-off keep future orders out; `status` changes over a row's life, so the time-varying warning applies.
- **Column that is a link (`orders.ShipToAddressID`):** the referenced rows are the entity (`ambiguous-links.md`), never a value table.
- **Float or timestamp:** grouped by exact value, with a warning when near-unique.
- **Boolean:** two values; context comes from several anchors per value.
- **List or embedding:** refused; a row holds no single value, and splitting lists changes the question (see Not doing).
- **Explicit `indices` naming absent values:** refused, as an absent primary key is today (`NotInTable`), naming each value and any present value it matches after case and space folding.
- **`WHERE` on the entity (the value itself, or an aggregation along a route):** selects values, as an entity filter does today.
- **`WHERE` on another column of `T` (`customers.segment = 'retail'`), as a top-level `AND` part:** restricts membership, so `V`, its links and the labels use only passing rows; written as value filters where `pushdown.rs` can.
- **`WHERE` on another column of `T` anywhere else (under `OR` or `NOT`):** holds for a value when any member row holds it, with a warning naming that reading.
- **Targets through `T` (transactions -> customers -> city):** the route ends with the `V` link and composes with the carried route and its tie rules.
- **Issue 5:** value table, as Decision 5; neither fan-out nor dedupe.
- **Warehouse versus memory:** one definition of `V`; a test asserts both paths give equal tables, labels and graphs.

## Not doing

- Folding case or whitespace, or splitting a value by another column.
- Splitting list columns into one value per element.
- Value history (slowly changing dimensions); the current value is the only one read.
- A per-request option to name the grouping or turn the count off.

## Tests

Python `test_per_value_entities.py` and Java `PerValueEntitiesTest.java`, the same cases:
- sales per `customers.city` through `transactions`: one prediction per non-null city, labels equal a direct `groupby`;
- `COUNT(orders.*)` per `orders.status`, and per `orders.city`;
- a link column as the entity gives the referenced table, with no value table;
- nulls left out and counted; the empty string a value; case variants named in a warning;
- float, timestamp and boolean columns; a list column refused;
- absent `indices` refused, naming them and the near match;
- a membership `WHERE` and an entity `WHERE`: labels equal a direct computation for each;
- `__kumo_rows` leaves out rows after the earliest anchor;
- issue 5: a link to a repeated column and to a keyless table, labels via the shared parent equal a direct computation, and the warning names the value table;
- DuckDB source path and in-memory path give equal value tables and labels;
- a 1M-row base table on DuckDB finishes within the label budget;
- a value table through the in-process model and a local NIM (the one-feature node shape);
- end to end on AdventureWorks: line sales per `addresses.City` (an ordinary column), matching a direct computation.
