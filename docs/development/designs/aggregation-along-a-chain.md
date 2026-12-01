# Aggregation along a chain of links

Status: reviewed, approved with changes (folded in below). Not yet implemented.

## Problem

`PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.id` is refused when `details` reaches `territories` only through `orders`: details → orders → territories.
The validator requires the aggregated table to point straight at the entity.
The model already sees multi-hop graphs; only the client's labels and validation stop at one link.

Failing tests: `test_aggregation_along_a_chain.py` and `AggregationAlongAChainTest.java`.

## Decision

No public API change in Python or Java.

1. **The unique shortest route, or refuse.**
   - Routes are enumerated link by link (foreign-key columns, not just tables), child to parent only, within the client's hop limit.
   - Accept when exactly one route has the fewest links, and use it. Longer routes are ignored, as 2.0 already does today when a direct link exists alongside a longer route (orders → territories alongside orders → customers → territories). This matches the prototype.
   - Refuse when two or more routes tie at the fewest links, and name each route by its link columns. A caller who means one of them can name its last link (`FOR EACH orders.territory_id`), as in `ambiguous-links.md`.
   - Child to parent only, so each aggregated row reaches at most one entity per example.
2. **The validator computes the route once, and the labels read it** (`sdm-pql/src/validator/join.rs`, `sdm-contract/src/pql.rs`):
   - The validated query carries the route as an ordered list of links, in place of the single join key.
   - The materializer stops working the link out again from the graph edges (`materialize.rs` `fetches`).
   - This bumps the internal validated-query format to version 3 and regenerates its schema. It is internal only.
   - The same carried route is how `ambiguous-links.md`'s link pick and the virtual entity table (planned) reach the labels, provided routes are computed over the full set of links, virtual links included.
3. **Labels** (`sdm-core/src/materialize.rs`, `materialize/label_query.rs`, `materialize/frames.rs`, `sdm-engine/src/frames.rs`):
   - **Middle steps:** one unwindowed lookup per step, from the entity keys toward the aggregated table, done once per distinct key and shared across examples. The source path uses the existing `Neighbors` request. The in-memory path gets a new `sdm-engine` step that follows one link with no window and no time column.
   - **Last step:** windowed, on the aggregated table's own time column, as today.
   - Each row keeps its example's position, so `aggregate` is unchanged.
   - `fetched` is keyed by route, not by table name.
4. **Providers:** no change. A one-statement pushed-down join for warehouses is a later optimisation, only if key lists between steps prove too large.

## Behaviour

- **Null key:** a row whose key is null at any step reaches no entity and is left out.
- **Repeated key in a middle table:** checked like any other repeated key, so it cannot double-count.
- **An entity that reaches no rows:** 0 for SUM and COUNT, no label for AVG, MIN and MAX, as with one link.
- **Filters:** filters inside the aggregation stay on the aggregated table.
- **Still refused for chains, with a clear message:** list-valued targets and the label-only operation.
- **Error message:** the old "an aggregation joins on one key" message is replaced by the route messages above.
- **Change against 1.0,** which refuses these queries: record it in the changelog.

## Tests

- The failing tests pass in Python and Java.
- Add:
  - AVG, MIN and MAX with an entity that reaches no rows;
  - a longer alternative route exists, and the shortest is used;
  - a hop with two foreign keys (refused, naming both link columns);
  - one DuckDB source-path test.
- Update the one-link refusal tests in `test_aggregation_join_paths.py`.
- End to end on AdventureWorks against a local NIM: line sales per territory and per subcategory. The labels must match a direct computation.
