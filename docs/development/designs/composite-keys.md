# Keys of several columns

Status: proposed, stage 2 design, not implemented.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another.
Refuse only when there is no answer at all.

## Problem

`offers` is keyed by `(offer_id, product_id)`, and `lines` points at an offer by both columns together.
The readers already capture such keys: `sdm-sql` `duckdb.rs:207-221`, `sqlite.rs:886-899`, `postgres.rs:659-675`, `snowflake.rs:905-927` and `:1060-1100`.
Databricks drops them (`databricks.rs:895`, `:940`), and its seed reader refuses them (`seed_cte`, `databricks.rs:697-703`); Snowflake's key text reader refuses them too (`snowflake.rs:663`).
The core then drops them: `sdm-schema/src/infer.rs:585-609` keeps only keys of one column, and `sdm-core/src/describe.rs:473-482` skips foreign keys of several pairs.
`sdm-schema/src/assemble.rs:440-447` refuses a link whose target has a key of several columns.
On the source path `refuse_composite_keys` (`sdm-core/src/materialize.rs:2640`) and `Graph::new` (`sdm-engine/src/graph.rs:150-165`) refuse any such table, whatever the query.
The in-memory path already folds the key into a hidden column (`sdm_engine::graph::folded_name`, `frame_identity::encode`), but its graph still refuses an edge to such a table (`graph.rs`, `validate`).
The model and NIM join on column tuples natively; only the client stops.

Failing tests: `test_composite_keys.py` and `CompositeKeysTest.java` (commit `0d502e1bb`).

## Decision

No public API change in Python or Java: `primary_key` is already `str | Sequence[str]` (Python) and a `List` (Java), and `Relationship` stays one column to one column.

1. **Ownership.**
   - Reading: each `sdm-sql` dialect returns every declared key and foreign key whole, with its column order.
   - Keeping: `sdm-schema` (`infer.rs` keys, `assemble.rs` links) and `sdm-core/src/describe.rs` keep keys and links of several columns.
   - Folding: `sdm-engine` alone, through `folded_name` and `frame_identity::encode`, for both paths. One codec, so the folded values cannot differ by route.
2. **The fold, on both sides of every link.**
   - A key of several columns is folded into `__kumo_key_<hex>`, as today in memory.
   - A foreign key of several columns is folded on its own table under `folded_name` of its columns, ordered as the target key's columns.
   - The graph, labels and model payload then see one column on each end, as for any other link.
   - The model payload keeps sending the folded column; tuple edges to the model are not needed for this fix.
3. **The source path uses the existing requests, not per-dialect fold SQL.**
   - `SampleEntities`, `Lookup` and `Neighbors` already take `key: Vec<String>` and a key set of several columns; the core asks for the component columns.
   - The core folds the returned rows with `frame_identity::encode`, and builds key sets for the next step from the component columns of the rows it holds.
   - Folding in each dialect's SQL is rejected: text of integers, escaping and collation differ by warehouse (the reference needed `_assert_warehouse_folds_like_pandas` to catch it).
   - `refuse_composite_keys` and the refusal in `Graph::new` are deleted; `Graph::new` keys such a table by its folded name, as the in-memory graph does.
4. **Per dialect.**
   - DuckDB, SQLite, Postgres: readers unchanged; seed joins of several columns already exist (`seed_key_columns`).
   - Snowflake: readers unchanged; the key text reader at `snowflake.rs:663` accepts several key columns, as the shared `sql.rs` join does.
   - Databricks: keys and foreign keys keep every column, grouped by constraint and ordered by `ORDINAL_POSITION`; `seed_cte` unpacks several key columns like the other dialects.
5. **`schema.relationships`** lists the link as `Relationship('lines', '__kumo_key_<hex>', 'offers', '__kumo_key_<hex>')`.
   - The assembler accepts a column with the `__kumo_key_` prefix by decoding its hex into the columns it names, each of which the table must hold.
   - So `Schema(schema.tables, schema.relationships)` rebuilds the same link.
   - This adds a value to an existing list of an existing type; no signature or type changes, so it is not a public API change.
   - Source columns starting with `__kumo_` are already refused, so the name cannot collide.
6. **A link to one column of a key of several** (`lines.offer_id -> offers.offer_id`) is read as the link of the whole key when the source table holds every key column by the same name.
   - It warns, naming the target table, its full key and the source columns used, and saying to pass the folded relationship to silence it.
   - When the source lacks a key column by that name, there is no answer: it is refused, naming the missing column.
7. **Inference in memory:** a table holding every column of another table's key of several columns, by name, is linked to it by the folded link, as single-column links are inferred by name today.
8. **`FOR EACH` on a table keyed by several columns stays refused.**
   - The message names the table and its full key, and no hidden name or sampler: "offers is keyed by (offer_id, product_id); a prediction for each entity of a key of several columns is not supported".
   - Supporting it needs tuple entity IDs in results and in caller-given entity lists, which is a public API change.

## Edge cases

- A float among a key's columns: a key the source declares is dropped, with a warning naming the table and the key's columns, and the table is left without a key; links to it are dropped in the same warning.
- A float key given by the caller in `primary_keys` is refused, naming the float column, since nothing else honours that request.
- A folded name over 200 characters, or one a column already holds: handled as the float case.
- Nulls: a row missing any part of its key is dropped, as a row missing a key of one column is today, and counted in the sanitization report.
- Nulls: a foreign key with any part null is no link for that row (SQL `MATCH SIMPLE`), as a null foreign key of one column is today.
- `frame_identity::encode` therefore yields a null fold for such a row instead of refusing (`component_null`).
- Key order: the key's order is the declared order (constraint ordinal, or the caller's `primary_keys` order); Snowflake's catalog gives table column order, which is used as declared.
- A foreign key's pairs are reordered to the target key's order before folding, so the source-side name and values line up pair by pair.
- A folded relationship naming the key's columns in another order is matched as a set and rewritten in the key's order.
- A foreign key of several columns to a unique constraint that is not the primary key: treated as a foreign key of one column to a non-key column is today.

## Not doing

- `FOR EACH` on a table keyed by several columns (needs an API change; owner decision).
- Sending tuple edges to the model instead of the folded column.
- Folding a float key, or folding in each dialect's SQL.
- Inferring a link of several columns from columns with different names.

## Tests

- The two failing files pass on every route: DuckDB, SQLite, frames in memory and a caller's own source, in Python and Java.
- `THROUGH_OFFERS` also needs fix A (`aggregation-along-a-chain.md`), since `lines` reaches `sellers` through `offers`.
- Rust: `infer.rs` keeps a key of two columns; `describe.rs` turns a foreign key of two pairs into one folded link, reordered; `assemble.rs` decodes a folded name and reads a one-column link as the whole key, with the warning.
- Rust: `frame_identity::encode` folds a row with a null part to null; the source and in-memory folds of the same rows are equal.
- Rust: SQL snapshot tests for Databricks' key and foreign key readers and `seed_cte` with two key columns, and Snowflake's key reader with two.
- One live run each on Databricks and Snowflake, on the authorized volume and as a one-time job, before landing.
- Contract: new `Sentence` variants and their wording in both hosts; generated schema files are regenerated, never edited by hand.
