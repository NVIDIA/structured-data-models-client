# Aggregation along a chain of links

Where several routes can be followed, a query now writes its path; `via` and the choice by rows reached are removed (`path-choice.md`).
A row on the route whose link is missing, or matches no row, now counts for no entity: the run reports it under `UNLINKED_ROWS` and goes on, and `allow_unlinked` is removed.
Where this page says otherwise, those hold.

The approved 7 December target-integrity contract supersedes this page's
permissive null-link behavior for selected multi-hop prediction targets. Every
event in the requested target windows must have the required links along its
selected route, including events excluded by a target `WHERE`. Missing parents,
absent bridge entries, ambiguous parents, and broken bridge edges alongside
valid ones are errors. Explicit `allow_unlinked=True` relationships and permitted
incomplete or unmatched composite keys remain unlinked; downstream required
links are still checked. A final reverse descent into an optional entity does
not require each parent to have a child entity; required intermediate links
remain checked. A declared forward alternate-key relationship stays required
even when a generated value table represents it with an internal reverse step.
Physically present future-dated parents or bridges establish link existence,
but contribute through their outgoing links only once temporally eligible.
Entity filters and nested filtering subqueries do not acquire this integrity
rule. Ordinary logical single-hop targets remain permissive, including when
internal value tables implement the relationship.

Validation uses bounded scans and local checks even when source filters return
extra rows. Results are cached only within one request. Untimed intermediate
tables share validation across target windows; timed intermediate tables can
require a separate scan for each distinct upper cutoff. Exhausted read or
memory limits cause a clear error rather than partial totals. Current mappings
cannot establish historical mapping changes that were never recorded.

Status: reviewed, approved with changes (folded in below). Tie handling changed by owner decision: warn, do not refuse.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another. Refuse only when there is no answer at all.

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

5. **Routes that meet at a shared parent** (stage two, after the upward-only route lands). Reviewed; findings folded in.
   - **The case:** `B.customer_id → customers` and `transactions.customer_id → customers`, then `PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH B.id`. No upward route joins transactions to B; both point up at customers (P).
   - **Ranking, not refusal:**
     - A route that goes only upward always beats a shared-parent route.
     - Among shared-parent routes, the nearest shared parent wins: fewest links over the whole route. Then the tie rules in point 1 apply, with the alphabetical rule reading the target side and then the entity side.
     - The whole route stays within the hop limit. Only when no route exists is the query refused.
     - A distant shared parent, such as `countries`, is therefore used only when nothing nearer exists, and the warning says so plainly.
   - **Meaning:** an entity row's label is the aggregate over the target rows whose ancestor at P is the entity row's P. A target row may count toward several entity rows, for example two cards of one customer, which is the intended meaning. The entity row's own time column does not limit the label; the window applies only to the target table.
   - **Null or dangling link from the entity to P:** that entity row gets no label (not 0). The warning counts such rows. Both the source path and the in-memory path behave this way.
   - **Warning:** always emitted. It names P and what each label counts, for example "each B row counts the transactions of its customer". It never suggests `FOR EACH B.customer_id`, because that would change the entity.
   - **Labels:** walk up from the entity keys to their distinct P keys. Walk down once from those P keys to the target table, with the window on the target table. Copy each P's total to every entity row under it. The upward walk is a new step in both the source and in-memory paths.
   - **Format:** the validated query carries the entity-side link as its own field, separate from the target-side route (internal format version 4).
   - **Changelog:** adding a direct link later, such as `transactions.card_id`, switches the label to the upward route. Say so.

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
  - a B row with a null or dangling customer gets no label, and is counted in the warning;
  - a near and a distant shared parent: the nearer is used, and the warning lists both;
  - two B rows with the same customer both get that customer's total;
  - an upward route and a shared-parent route both exist: the upward one is used;
  - no route at all: still refused.
- Update the one-link refusal tests in `test_aggregation_join_paths.py`.
- End to end on AdventureWorks against a local NIM: line sales per territory and per subcategory. The labels must match a direct computation.
