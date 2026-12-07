# Generated coverage

Status: draft, revised after the first review.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn; refuse only when no answer exists.
Owner, 1 Dec: no release candidate goes out until the space of schemas and queries below runs clean.

## Problem

Every fix so far started from a query someone hit, and its tests prove that query, not the class it belongs to.
A partner's report sampled the space at random and a third of it was refused or wrong.
Messages that need an agent to read them are a product defect: partners cannot wire agent skills into their workflow.

## Decision

A test suite that generates schemas and queries, runs each through the public API, and judges every outcome by machine against an independent oracle.
No public API change; test code only, plus the fixes it finds.

### 1. Cases

A case is a schema (tables as Arrow, keys, links, time columns), a query, and call options (indices, anchors, candidates).
It is written by a case codec as Arrow IPC plus a JSON file, so a saved case is replayed exactly by Python and Java and kept as a regression example.

Schemas are built by a topology generator, not drawn from a fixed list of shapes, so combinations nobody wrote by hand are reached (owner, 1 Dec).
It grows a graph of tables from the aggregated table outward, by settings each case draws:
- Depth: 1 to 6 links between the aggregated table and the entity table.
- Fan-out: dimensions per table, so one level of fan-out is a star and dimensions with dimensions of their own are a snowflake.
- Reconvergence: two routes meeting at one table (a diamond), and the entity and the aggregated table pointing at one parent (a shared parent).
- Special links: a bridge table (many-to-many), a one-to-one extension table, two links into one parent, a table linked to itself, a table nothing links.
Star, snowflake, chain and diamond are named settings, always in the covering set; the partner's schema and AdventureWorks are fixed cases beside them.

Each table, link and key then draws:
- Keys: one column, several columns, none, the time column inside the key, a key with repeats or nulls.
- Links: integer, text, date and decimal columns; nullable; naming absent rows; to a column that is not a key; of several columns.
- Column types: every dtype the client reads, including lists, decimals, zoned timestamps, booleans, and `YYYYMMDD` integer and text dates.
- Time: none, one column, or only a `YYYYMMDD` key.
- Tens of rows a table, with values drawn to hit edges: window bounds, nulls, `-0.0`, case variants.

Queries are assembled from parts against the built schema, each part drawn independently:
- the entity: a key, a link column or a plain column, of any table at any depth from the aggregated one;
- the target: every aggregation over every table a route reaches, a fixed or `-INF` window start, a threshold making it a class, or a static column as the class;
- filters: on the target's rows, on the entities, and on a linked table's column;
- options: rankings with and without `candidates=`, hops, context anchors.

The whole product is millions of cases, so the PR tier takes a covering set in which every pair of settings, schema and query alike, appears together at least once.

### 2. The oracle

A pandas implementation written from this section, sharing no code with the client.
It gives the expected outcome of a case: the entities and their labels at each anchor, or the register entry that refuses it.
It holds only approved semantics; each owner override lands with its design and its part of the oracle.

- **Entities:** the rows of the entity table, or the distinct non-null values of a plain column as they are now (`per-value-entities.md`); the oracle computes which entities are predicted and checks every context anchor against the rules of the window (no anchor whose window reaches past the data), so a dropped entity, a wrong anchor or leakage fails.
- **Related rows:** the rows of the aggregated table that a route of links joins to the entity; each counts once per entity and may count toward several.
  A row with a null key at any step reaches nothing.
- **Routes:** the oracle enumerates routes itself and applies the tie rules itself (fewest links, then coverage within 10 points, then plain link names, then order of link columns), and the client's `ROUTE_CHOSEN` warning, read from its fields, must name the same route.
- **Window:** a row counts when its time is after `anchor + start` and at or before `anchor + end`; a null time or a null value is skipped (`sdm-engine/src/labels.rs:291-300`).
- **Aggregations:** `SUM`, `COUNT` (0 when empty); `AVG`, `MIN`, `MAX` (no label when empty); `COUNT_DISTINCT`; `FIRST` and `LAST` by time, ties broken as the client documents; `LIST_DISTINCT` as a set.
  Labels are compared as float32, the client's label type, with integer sums added exactly first.
- **Through a shared parent:** an entity whose link to the parent is null gets no label (`aggregation-along-a-chain.md:48`); a value only one side of a link to a repeated column holds gets 0 (`per-value-entities.md:46`).
- **Filters:** inside an aggregation, on the aggregated table; on a value entity, split into the value part and the member part, `OR` and `NOT` lifted (`per-value-entities.md:53-59`).
- **Targets:** a comparison gives a binary class; a static column its value as the class; a ranking with `candidates=` one count per candidate, its label the set of candidates with a positive count.
- **Historical model inputs (case 21, 6 Dec):** an entity with reachable configured parent clocks is available only when every nearest parent clock exists and is at or before its cutoff. Explicit unavailable scored identities are refused; unavailable context rows are excluded. This does not change the future rows that define ground truth. Cases exercising this boundary also check the public `labels` API at every historical anchor and repeat materialization with independently eligible indices. For a ranking, raw `LIST_DISTINCT` labels retain every target ID, including IDs outside the selected ranking candidates. Saved cases carry these raw labels for the Java replay before its materialization refusal check.

### 3. Outcomes, both ways

The client's outcome must equal the oracle's:
- the oracle answers: the client answers, with the same entities, anchors and labels;
- the oracle refuses with a register entry: the client refuses with that entry's sentence.

So a refusal where an answer exists fails, an answer where the register says none exists fails, and so does any internal error.

### 4. The refusal register

`tests/generated/refusals.py`: one entry per refusal the client may give: the sentence it is keyed on, a predicate over the case, the reason no answer exists, the remedy, and the owner's approval date.
It is keyed on the sentence, the stable identifier of one refusal (`Sentence` in `sdm-contract`), not the coarse public code; tests read it through the test-only accessor each host already has.
Adding an entry is an owner decision.

### 5. Checks on every outcome

- No message or warning names an internal table or column (`__kumo_`).
- Every refusal names the caller's tables, columns or values, and gives a remedy.
- A structured remedy (a link to append, a key to name, a check to skip) is applied and the case re-run, and must then be answered; a prose remedy is reviewed with its register entry.
- Every warning has its code, is true (the route it names is the route the labels follow), and is given once.
- Frames, DuckDB and SQLite give the same outcome, and the same labels on draws that take every row.
- Java gives the oracle's outcome on the saved cases.
- On a sample per PR, the in-process model predicts end to end, to catch a request the model refuses.

### 6. Tiers

- Every PR: a covering set holding every pair of dimension values at least once, plus every saved case; under five minutes.
  Java runs the saved cases, in one JVM.
- Nightly: Hypothesis draws a large budget at random and shrinks a failure to the smallest case, which is saved; the hosted endpoint gets a sample; a scale tier runs a few shapes at a million rows against a time budget.
- Weekly: a sample of saved cases on live Databricks and Snowflake.

### 7. Hand-written checks

A few of the feature tests' pandas checks stay as they are, as checks on the oracle itself; the rest move onto it.

## Order

1. Case codec, generator, oracle for the approved semantics, register drafted from today's refusals (each with a recommendation), checks; a first run over the dimensions the 2.0.1 fixes touch.
2. Fix what it finds, failing case first, Python and Java.
3. The owner's overrides (1 Dec), each a short design, its oracle part and its fix: a filter on a linked table's column, a link column as the predicted class, a one-to-one extension table, top-k up to the candidate count, multi-label on a plain column with `candidates=`, `COUNT_DISTINCT` on a link column, many-to-many (each row once per entity), a `YYYYMMDD` key as the time column.
4. Widen to every dimension; the release candidate is built only from a clean nightly.
5. Last, the support matrix: each shape of schema and query, answered or refused with the reason and the remedy, written from a run, for partners to read before they integrate.

## Not in scope

- A second time column per table, and `FOR EACH` over a key of several columns: refused, each with its workaround in the message (owner, 1 Dec).
- Range joins: outside PQL; the message gives the workaround of a materialized bridge table.
