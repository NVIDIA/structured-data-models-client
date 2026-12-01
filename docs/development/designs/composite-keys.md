# Keys of several columns

Status: proposed, stage 2 design, revised after review (P1s and owner direction folded in); not implemented.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another.
Refuse only when there is no answer at all.

## Problem

`offers` is keyed by `(offer_id, product_id)`, and `lines` points at an offer by both columns together.
The readers already capture such keys: `sdm-sql` `duckdb.rs:207-221`, `sqlite.rs:886-899`, `postgres.rs:659-675`, `snowflake.rs:905-927` and `:1060-1100`.
Databricks drops them (`databricks.rs:895`, `:940`), its seed reader refuses them (`seed_cte`, `:697-703`), and so does Snowflake's key text reader (`snowflake.rs:663`).
The core then drops them: `sdm-schema/src/infer.rs:585-609` keeps only keys of one column, and `sdm-core/src/describe.rs:473-482` skips foreign keys of several pairs.
`sdm-schema/src/assemble.rs:440-447` refuses a link whose target has a key of several columns.
On the source path `refuse_composite_keys` (`sdm-core/src/materialize.rs:2640`) and `Graph::new` (`sdm-engine/src/graph.rs:150-165`) refuse any such table, whatever the query.
The in-memory path already folds the key into a hidden column (`folded_name`, `frame_identity::encode`), but its graph refuses an edge to such a table (`graph.rs`, `validate`), and the fold refuses nulls, floats, dates and timestamps.
The model and NIM join on column tuples natively; only the client stops.

Failing tests: `test_composite_keys.py` and `CompositeKeysTest.java` (commit `0d502e1bb`).

## Decision

No public API change in Python or Java: no new names, types, options or listed relationships.
`primary_key` is already `str | Sequence[str]` (Python) and a `List` (Java).

1. **Ownership.**
   - Reading: each `sdm-sql` dialect returns every declared key and foreign key whole, grouped by constraint, in key order.
   - Keeping: `sdm-schema` (`infer.rs` keys, `assemble.rs` links) and `sdm-core/src/describe.rs`.
   - The name codec (`folded_name`) moves down into `sdm-schema`, which `sdm-engine` already depends on; `sdm-schema` cannot call `sdm-engine`.
   - Folding values: `sdm-engine` alone (`frame_identity::encode`), for both paths, so the folded values cannot differ by route.
2. **Composite links are internal, not listed.**
   - `schema.relationships` stays single-column and never holds a composite link or a hidden name.
   - The schema keeps composite links in its own description, beside the keys; they survive copy, pickle and Java's copies, and an old pickle without them loads with none.
   - The printout shows them by real columns: `lines (offer_id, product_id) -> offers (offer_id, product_id)`.
   - Schema build reports them in one warning by real columns; no warning or message ever shows or asks for a hidden name.
   - `Schema(schema.tables, schema.relationships)` gets them back by re-reading the declared keys from the source, or by name inference from the frames (point 6).
   - Removing a table or changing its key removes its composite links.
3. **The fold, on both sides of every link, inside the core only.**
   - A key of several columns is folded into one hidden column, and each foreign key of several columns on its own table, its parts ordered as the target key's.
   - The graph, labels and model payload see one column on each end; the hidden names never leave the core.
   - A name past 200 characters uses a fixed digest of the codec's name instead, so the length never refuses.
4. **The source path uses the existing requests, not per-dialect fold SQL.**
   - `SampleEntities`, `Lookup` and `Neighbors` already take `key: Vec<String>` and key sets of several columns; the core asks for the parts and folds the returned rows in Rust.
   - Key sets for the next step are built from the parts of the rows the core holds.
   - Folding in each dialect's SQL is rejected: text of numbers, escaping and collation differ by warehouse.
   - `refuse_composite_keys` and the refusal in `Graph::new` are deleted; `Graph::new` keys such a table by its folded name, as the in-memory graph does.
5. **Per dialect.**
   - DuckDB, SQLite, Postgres: readers unchanged; seed joins of several columns already exist (`seed_key_columns`).
   - Snowflake: keys come from `SHOW PRIMARY KEYS` and `SHOW UNIQUE KEYS`, grouped by constraint name and ordered by `key_sequence`; the key text reader (`:663`) accepts several columns.
   - Databricks: keys keep every column, ordered by `ordinal_position`; foreign keys join `key_column_usage` to itself on `position_in_unique_constraint = ordinal_position` (replacing `constraint_column_usage`, `databricks.rs:678`) to pair the columns; `seed_cte` unpacks several key columns like the other dialects.
6. **Inference in memory:** a table holding every column of another table's key of several columns, by name, is linked to it, as single-column links are inferred by name today.
7. **A link to one column of a key of several** (`lines.offer_id -> offers.offer_id`):
   - When the source table holds every key column by the same name, it is read as the link of the whole key, with a warning naming the target table, its full key and the columns used.
   - Otherwise it resolves as `per-value-entities.md` resolves a link to a non-key column (issue 5): a link to the value table `V(offers.offer_id)`, with its warning.
8. **`FOR EACH offers.offer_id`** follows `per-value-entities.md`'s order: primary key, then single-column foreign key, then value table; here it is a value entity, one prediction per distinct `offer_id`.
   - PQL cannot name several columns without new grammar, so a prediction for each whole `(offer_id, product_id)` is not expressible; the parser's existing refusal is the only one left.
9. **Route warnings and tie rules** (`aggregation-along-a-chain.md`, `ambiguous-links.md`) render and sort a composite link by its real columns, `lines.(offer_id, product_id)`, never by hex.

## Edge cases

- Every part folds exactly, as single-column keys already do (`sdm-engine/src/keys.rs:125-140`): integers of any width, text, decimals with scale and floats by their bits, through `Key`.
- Dates and timestamps fold exactly as integers: days since the epoch, and UTC nanoseconds after normalising the unit; this replaces the generic error at `frame_identity.rs:118-122`.
- A part of a type that truly cannot be folded (none known among key types) gets a named warning naming the table, key and column; the table keeps no key and its composite links are dropped in the same warning.
- Nulls: a row missing any part of its key is dropped, as a row missing a key of one column is today, and counted in the sanitization report.
- Nulls: a foreign key with any part null is no link for that row (SQL `MATCH SIMPLE`); `encode` yields a null fold instead of refusing (`component_null`).
- Types are checked pair by pair: widths of integers, whole decimals and text encodings already fold alike; a safe cast (integer to decimal, date to timestamp) is applied with no warning.
- A pair whose types cannot be made equal (text against integer) drops that link, with a warning naming both columns and types.
- Key order is the declared order (constraint ordinal, `key_sequence`, or the caller's `primary_keys` order); a foreign key's pairs are reordered to it before folding.
- A foreign key of several columns to a unique constraint that is not the primary key: treated as a single-column link to a non-key column is (point 7, second case).

## Not doing

- A prediction for each whole key of several columns (needs new PQL grammar).
- Listing composite links in `schema.relationships`, or any public hidden name.
- Sending tuple edges to the model instead of the folded column.
- Folding in each dialect's SQL, or inferring links from differently named columns.

## Tests

The two failing files change their expectations as follows, in Python and Java, on DuckDB, SQLite, frames in memory and a caller's own source:
- `schema.relationships` holds only single-column links, `OFFERS_TO_PRODUCTS` and `OFFERS_TO_SELLERS`, and no `__kumo` name.
- The printout shows `(offer_id, product_id)` on both ends, and schema build gives one warning naming that link by real columns.
- A schema rebuilt from its tables and relationships, and a pickled or copied one, still labels `THROUGH_OFFERS` correctly.
- `FOR EACH offers.offer_id` gives one label per distinct `offer_id`, matching a direct computation; it needs `per-value-entities.md` landed.
- A link to one column of the key, when the source lacks the other: labels through the value table, with a warning.
- The float test becomes: the key `(offer_id, price)` is kept and labels match; new cases with a date, a timestamp and a decimal with scale as a part.
- `THROUGH_OFFERS` also needs fix A (`aggregation-along-a-chain.md`), since `lines` reaches `sellers` through `offers`.

Rust:
- `infer.rs` keeps a key of two columns; `describe.rs` turns a foreign key of two pairs into one composite link, reordered; `assemble.rs` reads a one-column link as the whole key, with the warning.
- `encode` folds a null part to null, and floats, dates, timestamps and decimals exactly; the source and in-memory folds of the same rows are equal.
- A pair type mismatch warns; a safe cast does not.
- SQL snapshot tests: Databricks' key reader, its foreign key reader with a two-column foreign key, and `seed_cte` with two key columns; Snowflake's `SHOW PRIMARY KEYS` grouping and key reader with two.
- One live run each on Databricks and Snowflake, on the authorized volume and as a one-time job, before landing.
- Contract: new warning sentences and their wording in both hosts; generated schema files are regenerated, never edited by hand.
