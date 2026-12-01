# Aggregation along a chain of links

Status: proposed, not implemented.

## Problem

`PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.id` is refused when `details` reaches `territories` only through `orders`: details → orders → territories.
The validator requires the aggregated table to point straight at the entity.
The model already sees multi-hop graphs; only the client's labels and validation stop at one link.
The old prototype client answered these queries with one join along the route.

Failing tests: `test_aggregation_along_a_chain.py` and `AggregationAlongAChainTest.java`.

## Decision

No API change.

1. **Validator** (`sdm-pql/src/validator/join.rs`):
   - Accept an aggregation when exactly one shortest route of child-to-parent links joins the aggregated table to the entity table, and each step has exactly one foreign key.
   - Refuse when there is no route, or when there are two or more shortest routes; the message then names every candidate route.
   - Child-to-parent only, so every aggregated row reaches at most one entity and nothing is counted twice.
2. **Labels** (`sdm-core/src/materialize.rs`, `materialize/label_query.rs`, `materialize/frames.rs`):
   - A fetch carries a route, an ordered list of links, instead of one link.
   - Rows are fetched with the existing requests: one unwindowed `Neighbors` step per middle table, starting from the entity keys, then one windowed `Neighbors` on the aggregated table.
   - Each row keeps the position of the example it belongs to, so `aggregate` is unchanged.
   - The time window is read from the aggregated table's own time column only. Middle tables are never windowed.
   - `fetched` is keyed by route, not by table name. This also removes the overwrite bug that fix C would otherwise hit.
3. **Providers:** no change. A one-statement pushed-down join for warehouses is a later optimisation, only if key lists between steps prove too large.

## Behaviour

- A row whose key is null at any step reaches no entity and is left out, as a null key is today for one link.
- An entity that reaches no rows gets 0 for SUM and COUNT, and no label for AVG, MIN and MAX, as for one link today.
- Filters inside the aggregation stay limited to the aggregated table. Filters on other tables along the route are out of scope.
- This changes behaviour against 1.0, which refuses these queries. Record it in the changelog.

## Tests

- The new failing tests pass, in Python and Java.
- Update the refusal tests that assumed one link: `test_two_hops_are_refused_by_naming_the_route`, the C → B → A case in `test_the_route_is_only_offered_upward`, and that module's docstring.
- End to end on AdventureWorks against a local NIM: line sales per territory and per subcategory. The labels must match a direct computation.
