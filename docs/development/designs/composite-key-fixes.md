# Fixes for keys of several columns

Tests: `test_composite_keys_adversarial.py`.
Each label there is checked against a plain SQL join.
This note says what each fix is and where it lives.

## Rules

1. A key with a missing part (null or NaN) is no key.
   A child row with one links to nothing.
   A parent row with one is never an entity.
   One warning counts these rows.
   The key itself is kept.
   The schema keeps the key (`sdm-schema` `keys.rs`); the fold and the engine treat such a row as having no key; the core gives the warning.
2. A boolean can be a part of a key of several columns.
3. A key a source declares is checked for repeats, unless the source says it enforces its keys.
4. A link from one column to one part of a key of several columns reads that part's values.
5. One `Relationship` per part is not a way to link a key of several columns.
   The client says so, and says how to link it: match the names, or declare the key in the source.
   Only the message changes; nothing half-supports per-part links.
6. Relationships given by the caller never remove a link of several columns found by matching names.
7. A message never names an empty key. A link to a table whose key was left out adds no message of its own.

## Where each fix lives

| Problem | Layer that owns it | Fix |
|---|---|---|
| Bool part refused | Schema checks (`sdm-schema` `assemble.rs`) | Allow bool as a part (rule 2). |
| Null part: caller's key refused; SQLite's declared key dropped whole | Key rules (`sdm-schema` `keys.rs`) | Keep the key. Drop rows with a missing part. Warn with the count (rule 1). |
| NaN part: links on some sources only; Postgres query fails | Key sets (`sdm-engine` `keys.rs`) and the fold | A NaN part is missing (rule 1). It never goes into a key set, so no source sees it. |
| Date part vs timestamp part on SQLite | SQLite reader (`sdm-sql`), feeding the fold codec | The codec already folds a date as its midnight, the same as a timestamp at midnight, as SQL compares them. SQLite returns both as text, and key sets go back to it cast to text with a `T` (`2024-01-01T00:00:00`), which matches neither stored spelling. So the fix is the SQLite reader returning declared date and timestamp columns as typed times, and binding them back in the column's own spelling. That changes how every SQLite time column is read, so it is its own change. Still a known failure. |
| Repeated key from a caller's source, silent | Catalog reading (`sdm-contract` `catalog_read.rs`, the standard answer form a caller's Source uses) | In that form, a key is enforced only when the answer says so (rule 3). Built-in answers in that form always say; dialect readers (DuckDB's own catalog) keep their own rule. Change: a key a custom Source declares is now checked, so repeats are refused with the usual message. Cost: one read of the key columns per table with a declared key, per schema build, through `key_counts` when the Source has it, else a scan of only those columns. |
| Link to one part, child lacks the other, dropped | Link assembly (`sdm-schema` `fold.rs`) | Read it as a link to the part's values (rule 4). |
| One `Relationship` per part, misleading error | Link assembly (`sdm-schema`) | A clear refusal when building the schema (rule 5). |
| `relationships=` drops the link found by name | Link assembly (`sdm-schema` `assemble.rs`) | Also look for links by name when relationships are given (rule 6). |
| Warning says "the primary key of 'parents' is ." | Warnings (`sdm-contract` wording) | Name the columns and the reason (rule 7). |
| Text `FOR parents.a IN (...)` fails on frames | Core (`sdm-core` `materialize.rs`) | The core looked up the key's type in a table of values that frames do not hold. It now reads the type of the real column the values come from, once, in the core, so Python and Java get the same fix. |
| Java: date part refused in memory | Schema checks (`sdm-schema` `assemble.rs`, `infer.rs`) | A host names a timestamp `timestamp[us]`, read as a time (`Dtype::Time`); a time is a part of a key of several, as a date is. Fixed in the schema, so every host gets it. |
| Java: hidden name in a warning | Core message rendering (`sdm-contract` `names::shown`) | Java already takes warnings through the core's renderer, as Python does. The renderer has no rule for `__kumo_entity_ref_N`. Not reproduced yet: the Java replay that saw it was removed. |

## Boundaries

Key rules stay in `sdm-schema`.
How a value turns into key text stays in the fold codec in `sdm-engine`, the one codec for every source.
Readers only return typed values; they never decide what links.
Hosts (Python, Java) send data and show messages; they make no key decisions.

## Not changed

The payload may hold the folded key column `__kumo_key_...`.
It already holds other internal names, and the owner accepted it.
That test is turned around: the payload name is allowed, messages to users still hide it.
