# Aggregation along a chain of links

Status: reviewed, approved with changes (folded in below). Tie handling changed by owner decision: warn, do not refuse.

## Problem

`PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.id` is refused when `details` reaches `territories` only through `orders`: details → orders → territories.
The validator requires the aggregated table to point straight at the entity.
The model already sees multi-hop graphs; only the client's labels and validation stop at one link.

Failing tests: `test_aggregation_along_a_chain.py` and `AggregationAlongAChainTest.java`.

## Decision

No public API change in Python or Java.

1. **A deterministic route, with a warning when there is a choice.**
   - Routes are enumerated link by link (foreign-key columns, not just tables), child to parent only, within the client's hop limit.
   - Pick a route by these rules, in order, until one route is left:
     1. Fewest links.
     2. Coverage: the route whose links are non-null on clearly more rows, at least 10 percentage points more. Measured once per request with the existing key-count request. Smaller differences do not decide, so the pick does not flip as data changes slightly.
     3. Plain name: a link whose column is named after the key it points to (`order_id` to `orders.order_id`) beats a role link (`return_order_id`).
     4. Alphabetical by link names (`table.fk_column`, in order). Never declaration or internal order, so the result is always deterministic.
   - When more than one route exists, warn rather than refuse. The warning names the chosen route and the rule that decided, lists every route found (capped at 10, with "and N more"), and says that `FOR EACH <table>.<link column>` chooses the last link (see `ambiguous-links.md`). It uses the client's existing warning channel in Python and Java, with the routes as structured data where that channel allows.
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

5. **Routes that meet at a shared parent** (stage two, after the upward-only route lands):
   - The case: `B.customer_id → customers` and `transactions.customer_id → customers`, then `PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH B.id`. No upward route joins transactions to B; both point up at customers.
   - Rule: a route may go up from the aggregated table to a shared parent P, and up from the entity to the same P. The label for an entity row is the aggregate over the target rows whose ancestor at P equals the entity row's ancestor at P. Each entity row has exactly one P, so nothing is counted twice within one label. A target row may count toward several entity rows, for example two cards of one customer, which is the intended meaning.
   - Precedence: a route that goes only upward always beats one that meets at a shared parent. Shared-parent routes are considered only when no upward route exists, and then the tie rules in point 1 apply.
   - Whenever a shared-parent route is used, a warning names P and says what each label counts, for example "each B row counts the transactions of its customer". The tie warning, when there is one, also lists the alternatives.
   - Labels: from the entity keys, follow the entity's upward steps to P, then P's downward steps to the target table, using the same unwindowed steps as point 3, with the window on the target table only. The validated query carries both segments.

## Behaviour

- **Null key:** a row whose key is null at any step reaches no entity and is left out.
- **Repeated key in a middle table:** checked like any other repeated key, so it cannot double-count.
- **An entity that reaches no rows:** 0 for SUM and COUNT, no label for AVG, MIN and MAX, as with one link.
- **Filters:** filters inside the aggregation stay on the aggregated table.
- **Still refused for chains, with a clear message:** list-valued targets and the label-only operation.
- **Messages:** the old "an aggregation joins on one key" refusal goes away; a target with no route at all is still refused.
- **Change against 1.0,** which refuses these queries: record it in the changelog.

## Tests

- The failing tests pass in Python and Java.
- Add:
  - AVG, MIN and MAX with an entity that reaches no rows;
  - a longer alternative route exists, and the shortest is used;
  - each tie rule deciding in turn (coverage, plain name, alphabetical), with a warning that lists the routes and names the deciding rule, including a hop with two foreign keys;
  - one DuckDB source-path test.
- Shared parent (stage two), in Python and Java:
  - B points at customers, and transactions point at customers: labels per B row match a direct computation, and a warning names customers;
  - two B rows with the same customer both get that customer's total;
  - an upward route and a shared-parent route both exist: the upward one is used;
  - no route at all: still refused.
- Update the one-link refusal tests in `test_aggregation_join_paths.py`.
- End to end on AdventureWorks against a local NIM: line sales per territory and per subcategory. The labels must match a direct computation.
