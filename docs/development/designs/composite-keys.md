# Keys of several columns

Since then: a key of several columns is written as a tuple, and a list is refused.
A link of several columns is given as its column pairs, `Relationship('Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'}, 'Budget')` (Java `Relationship.of`), and `schema.relationships` lists it.
No link of several columns is inferred from names (point 6 is removed), and a link to one column of such a key is refused, asking for the pairs (point 7).
Where this page says otherwise, those hold.

Status: approved; implemented, with the deviations listed under "Implementation notes".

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
   - Key checks: `can_identify` (`assemble.rs:48-60`, used at `:139` and `:586-593`) widens for parts of a key of several columns to date, timestamp and decimal; a key of one column keeps today's types.
   - `assemble.rs:595` allows the time column as a part of a key of several columns (point 9); since step 8 a key of only the time column is allowed too, the run reading a copy of the key as the time.
   - The name codec (`folded_name`) moves down into `sdm-schema`, which `sdm-engine` already depends on; `sdm-schema` cannot call `sdm-engine`.
   - Folding values: `sdm-engine` alone (`frame_identity::encode`), for both paths, so the folded values cannot differ by route.
2. **Composite links are internal, not listed.**
   - `schema.relationships` stays single-column and never holds a composite link or a hidden name.
   - The schema keeps declared composite links in the private `_inference` (Python) and `inference` (Java), not in `_core_description`, which unpickling strips (`schema.py:1220`); they survive copy and pickle, and an old pickle without them loads with none.
   - They take part in equality in both hosts: Java `equals` (`Schema.java:750`) compares them, though not the rest of `inference`.
   - The printout shows them by real columns: `lines (offer_id, product_id) -> offers (offer_id, product_id)`.
   - Schema build reports them in one warning by real columns; no warning or message ever shows or asks for a hidden name.
   - Python `Schema(tables, relationships)` uses only the relationships supplied, including an explicit empty list; it does not infer compound links by name. Use `snapshot()`, copy or pickle to preserve the existing schema's compound links. `from_data` and `from_source` remain the inference entry points.
   - Compound links cannot be expressed in the single-column `relationships` list, so a rebuild from only tables and relationships does not preserve them.
   - Removing a table or changing its key removes its composite links.
3. **The fold, on both sides of every link, inside the core only.**
   - A key of several columns is folded into one hidden column, and each foreign key of several columns on its own table, its parts ordered as the target key's.
   - The graph, labels and model payload see one column on each end; the hidden names never leave the core.
   - A name past 200 characters uses a fixed digest of the codec's name instead, so the length never refuses.
4. **The source path uses the existing requests, not per-dialect fold SQL.**
   - `SampleEntities`, `Lookup` and `Neighbors` already carry `key: Vec<String>` and key sets of several columns, and DuckDB, SQLite and Postgres already bind them; Databricks and Snowflake do not (point 5).
   - The core asks for the parts and folds the returned rows in Rust.
   - Key sets for the next step are built from the parts of the rows the core holds.
   - Folding in each dialect's SQL is rejected: text of numbers, escaping and collation differ by warehouse.
   - `refuse_composite_keys` and the refusal in `Graph::new` are deleted; `Graph::new` keys such a table by its folded name, as the in-memory graph does.
5. **Per dialect.**
   - DuckDB, SQLite, Postgres: readers unchanged; seed joins of several columns already exist (`seed_key_columns`).
   - Snowflake: keys come from `SHOW PRIMARY KEYS` and `SHOW UNIQUE KEYS`, grouped by constraint name and ordered by `key_sequence`; the key text reader (`:663`) accepts several columns.
   - Databricks: keys keep every column, ordered by `ordinal_position`; foreign keys join `key_column_usage` to itself on `position_in_unique_constraint = ordinal_position` (replacing `constraint_column_usage`, `databricks.rs:678`) to pair the columns; `seed_cte` unpacks several key columns like the other dialects.
   - Both, `key_text`: `coerced` (`key_text.rs:316-326`) accepts every seed part column (`seed_key_columns`), not only `key`, `key_1`, `key_2` and a timestamp.
   - Both, binding: each part binds by its own exact type, not `key_type` (`:377-386`): integer as `bigint`/`NUMBER`, decimal with a fraction as its exact text cast to `decimal(p,s)`/`NUMBER(p,s)`, date as `date`/`DATE`, timestamp as `timestamp`/`TIMESTAMP_NTZ` from UTC text, float as `double`/`FLOAT`, text as `string`/`VARCHAR` (`databricks.rs:1262`, `snowflake.rs:530`).
   - A key of one column keeps today's binding, which matches the old client.
6. **Inference in memory:** a table holding every column of another table's key of several columns, by name, is linked to it, as single-column links are inferred by name today.
7. **A link to one column of a key of several** (`lines.offer_id -> offers.offer_id`):
   - When the source table holds every key column by the same name, it is read as the link of the whole key, with a warning naming the target table, its full key and the columns used.
   - Otherwise it resolves as `per-value-entities.md` resolves a link to a non-key column (issue 5): a link to the value table `V(offers.offer_id)`, with its warning.
8. **`FOR EACH offers.offer_id`** follows `per-value-entities.md`'s order: primary key, then single-column foreign key, then value table; here it is a value entity, one prediction per distinct `offer_id`.
   - `FOR EACH offers.(offer_id, product_id)` selects each complete primary key in declared order. Duplicate complete keys cause an error. Rows with missing parts are excluded with a warning.
9. **The time column as a key part** (`(id, snapshot_date)`): it keeps its role as the row's time for windows and for hiding rows after the anchor; it is also folded into the row's identity.
   - A foreign key holding it points at one snapshot; that parent row is hidden before its time like any other row.
10. **Route warnings and tie rules** (`aggregation-along-a-chain.md`, `ambiguous-links.md`) render and sort a composite link by its real columns, `lines.(offer_id, product_id)`, never by hex.

## Edge cases

- Every part folds exactly, as single-column keys already do (`sdm-engine/src/keys.rs:125-140`): integers of any width, text, decimals with scale and floats by their bits, through `Key`.
- Dates and timestamps fold exactly as integers: days since the epoch, and UTC nanoseconds after normalising the unit; this replaces the generic error at `frame_identity.rs:118-122`.
- A part of a type that truly cannot be folded (none known among key types) gets a named warning naming the table, key and column; the table keeps no key and its composite links are dropped in the same warning.
- Nulls: a row missing any part of its key is dropped, as a row missing a key of one column is today, and counted in the sanitization report.
- Nulls: a foreign key with any part null is no link for that row (SQL `MATCH SIMPLE`); `encode` yields a null fold instead of refusing (`component_null`).
- Postgres `numeric` with no precision arrives as text, so its parts fold through `read_numbers` (`keys.rs:154`), keeping `1.0` and `1.00` equal.
- Types are checked pair by pair: widths of integers, whole decimals and text encodings already fold alike; a safe cast (integer to decimal, float32 to float64, date to timestamp) is applied with no warning.
- A pair whose types cannot be made equal (text against integer) drops that link, with a warning naming both columns and types.
- Key order is the declared order (constraint ordinal, `key_sequence`, or the caller's `primary_keys` order); a foreign key's pairs are reordered to it before folding.
- A foreign key of several columns to a unique constraint that is not the primary key: treated as a single-column link to a non-key column is (point 7, second case).

## Not doing

- Listing composite links in `schema.relationships`, or any public hidden name.
- Sending tuple edges to the model instead of the folded column.
- Folding in each dialect's SQL, or inferring links from differently named columns.
- Keeping compound links through a Python rebuild from `tables` and `relationships`. Snapshot, copy and pickle keep them.

## Tests

The two failing files change their expectations as follows, in Python and Java, on DuckDB, SQLite, frames in memory and a caller's own source:
- `schema.relationships` holds only single-column links, `OFFERS_TO_PRODUCTS` and `OFFERS_TO_SELLERS`, and no `__kumo` name.
- The printout shows `(offer_id, product_id)` on both ends, and schema build gives one warning naming that link by real columns.
- A pickled, copied or snapshotted schema still labels `THROUGH_OFFERS` correctly. Rebuilding it with only scalar relationships leaves that route disconnected.
- `FOR EACH offers.offer_id` gives one label per distinct `offer_id`, matching a direct computation; it needs `per-value-entities.md` landed.
- A link to one column of the key, when the source lacks the other: labels through the value table, with a warning.
- The float test becomes: the key `(offer_id, price)` is kept and labels match; new cases with a date, a timestamp and a decimal with scale as a part, and `(id, snapshot_date)` with the time column as a part.
- Equal schemas compare equal after pickle, and a schema without the composite link does not.
- `THROUGH_OFFERS` also needs fix A (`aggregation-along-a-chain.md`), since `lines` reaches `sellers` through `offers`.

Rust:
- `infer.rs` keeps a key of two columns; `describe.rs` turns a foreign key of two pairs into one composite link, reordered; `assemble.rs` reads a one-column link as the whole key, with the warning.
- `encode` folds a null part to null, and floats, dates, timestamps and decimals exactly; the source and in-memory folds of the same rows are equal.
- A pair type mismatch warns; a safe cast does not.
- `assemble.rs` accepts date, timestamp, decimal and time-column parts of a key of several columns, and still refuses them alone where it does today.
- `key_text::coerced` and both dialects' binding with three parts: decimal with a fraction, date and timestamp, bound exactly.
- SQL snapshot tests: Databricks' key reader, its foreign key reader with a two-column foreign key, and `seed_cte` with two key columns; Snowflake's `SHOW PRIMARY KEYS` grouping and key reader with two.
- One live run each on Databricks and Snowflake, on the authorized volume and as a one-time job, before landing.
- Contract: new warning sentences and their wording in both hosts; generated schema files are regenerated, never edited by hand.

## Third review, folded in

A time column inside a multi-column key is allowed at every place that refuses it today:
- `assemble.rs:595` and `:644` (`time_is_key`) when declared;
- `edit.rs:295` and `:339` when set by an edit, and `edit.rs:287` calls the widened `can_identify`;
- `refine.rs:137` keeps a source-read key that holds the time column, instead of dropping it.

A key that is only the time column is allowed since step 8: it stays the key, and the run reads a copy of it as the time.
For a Postgres key `(id, snapshot_date)`, the key is kept whole, and the time-column guess may pick `snapshot_date` (`refine.rs:75` no longer excludes key columns when the key has several), with the usual warning naming the guess.
Decimals arrive as float64 or text, so no separate decimal type is added; text decimals go through `read_numbers`.
A foreign-key read (`materialize.rs:2273`) lists each column once, even when the time column is also a key part.
Java `hashCode` matches the widened `equals`.

## Implementation notes

The fold is read back from the folded value for a key set: each part is written tagged by its kind, so the core reads a key set's folded values back into typed parts with no memo of the rows it read.
A date folds as the instant of its midnight, so a date meets a timestamp of that instant with no cast.
A part of a key of several columns that cannot identify a row alone (a date, a timestamp) keeps its own meaning; only the parts that can are marked identifiers.
Java has no public constructor from tables and relationships. Its edits keep the links, and setting a key of several columns finds the links to it by name.
Python's `Schema` compares by identity, so only Java's `equals` holds the links; Python's copies and pickles keep them.
Snowflake keys are still read from `DESCRIBE TABLE`, whose primary key flags give a key of several columns in column order rather than `key_sequence` order; `SHOW PRIMARY KEYS` and `SHOW UNIQUE KEYS` need recorded answers the offline Snowflake fixtures do not hold yet.
A foreign key of several columns to a unique constraint other than the primary key is left out with a warning rather than read through a table of values.
