# Routes in any direction

Since then, point 3 no longer picks among routes: where more than one can be followed, the query writes its path, and `via` is removed (`path-choice.md`).
A link points only at a primary key or a column declared unique, so a link to a repeated column is refused rather than read through a table of values.
A route that leaves the entity's row by a link up, as through a shared parent of cards and transactions, cannot be written, so it is refused; a key from the aggregated table to the entity is followed.
A table of values has no member filter any more: a condition on another column of its table after `FOR EACH` is refused.

Status: reviewed, revised; implemented.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn; refuse only when no answer exists.
Owner, 1 Dec: many-to-many counts each row once per entity (below, point 5).

## Problem

The generated suite (`generated-coverage.md`) finds three shapes refused although each has an answer:

- A link to a column that is not a key, as one step of a longer route: `facts.city -> shops.city`, then `shops -> regions`, `FOR EACH regions.region_id`.
- The values of a column of a table reached through a shared parent: `facts -> owners <- cards`, `FOR EACH cards.city`.
- Many-to-many through a bridge table: `promotions <- sale_promotions -> sales`, `PREDICT SUM(sales.amount, ...) FOR EACH promotions.promotion_id` (partner report, item 11).

One root cause: route search (`sdm-pql/src/validator/join.rs`, `routes` at 244, `shared` at 830) walks links only upward, or upward from both ends to one shared parent, and lists shared routes only when no upward route exists (283).
The first two shapes need up, then down, then up (a table of values is a parent of both tables holding the value); the third needs down, then up.
The labels give each key one owner entity and refuse a repeated key (`sdm-core/src/materialize.rs`, `reach`, 5734 and 5765), so a row reaching an entity by two paths, or several entities, cannot be counted.

2.0.1 has not been released: the answers to keep are those 2.0.0 gave, which follow one upward link.

## Decision

No public API change in Python or Java.

1. **A route is a list of steps**, each a link followed up (child to parent) or down (parent to child), read from the aggregated table to the entity's.
   The validated query carries the steps in place of `target_side` and `entity_side`; the internal validated-query format and contract versions bump.
   Since the internal format's version 8 the query's plan (`rust/crates/sdm-plan`) carries the steps, and the checked query does not.
2. **Kinds**, searched in this order, stopping at the first kind that has a route, so a schema with an upward route lists, warns and validates as it does now:
   1. Up only.
   2. Down only (the entity's table is a child of the aggregated one).
   3. One turn: up then down (a shared parent) or down then up (a bridge).
   4. Two turns: up, down, up.

   No route turns more than twice or goes down more than once in a row of steps; no table appears twice, so a cycle is never walked, and a link from a table to itself is only ever a whole route of one step, up.
   A pass through a table of values, up into it and straight down out of it, is one step up, as the link to a repeated column it stands for is one link: it neither turns the route nor adds a hop.
3. **Choice within the kind:** fewest links first. Parallel relationships require `via`; other ties use actual row reach, then link names, as [path choice](path-choice.md) specifies. The former 10-point non-null threshold and role-name preference no longer apply.
   Within one turn a bridge of two links beats a shared parent of three, so the partner's promotions query never counts every sale of the promotion's country through a hub.
4. **A named link** (`FOR EACH T.c`, `c` a link to the entity table) is the last step of every route: the route to `T` may be of any kind; only where none reaches `T` do the routes reach the entity's table without it, as today.
   The warning of a route with a turn offers naming the link as the way to choose another, such as `FOR EACH sale_promotions.promotion_id`.
5. **Meaning:** an entity's label aggregates the set of the aggregated table's rows the route joins to it; each row counts once per entity, and may count toward several.
   - Many-to-many: a sale linked to two promotions counts in full toward each; a sale with two products of one category counts once toward that category.
   - A null or dangling key at any step joins nothing.
   - An entity whose leading up steps, read from its own side, break (a null or dangling link on them) has no label, as a shared parent's entity has today; past the first down step, an entity joined to no row gets 0 for `SUM` and `COUNT`, no label otherwise.
   - The aggregation window applies to the selected clock's rows. Every dated intermediate row must also be available by that example's cutoff: each future-label aggregation's own upper bound; the example's anchor for history and model inputs, or an earlier history upper bound. Lag reads retain each original example's anchor. A null intermediate time joins nothing; equality with the cutoff is included. Different target horizons never share the widest horizon as an availability cutoff.
6. **Labels** walk from the entity keys toward the aggregated table, keeping each (entity, key) pair once at every step, so no primary key is needed on the aggregated table:
   - a route-up step, walked from the entity's side, is a `Neighbors` read keyed by the link column; a route-down step is a lookup by key;
   - each distinct key is read once over the union of the examples' windows and filtered per example in memory, so a hub table costs its keys once, not once per entity;
   - dated intermediates retain a separate route group for each example and enforce its cutoff after reading the step, including when the Source returns extra rows; undated routes share the walk for repeated examples of one entity;
   - a table of values in the middle of a route costs no read, since its key is the value already held, and adds no hop; where the entity is a value of a column, the entity's member filter and masked column apply to the rows the walk passes through (`per-value-entities.md`);
   - in memory, `parent_rows` (`sdm-engine/src/frames.rs:1048`) serves the lookups, and the windowed read gains a last step looked up by the aggregated table's key (today only child to parent, 939);
   - the reads a route carries are bounded by the source's existing fallback row and memory allowances. Each step bounds both distinct keys and key associations; exceeding either is refused as `UNSUPPORTED_REQUEST` with rule `route_keys`, naming the table, column, count and limit. Label reads also count each row's memberships across groups before allocating sorted indexes, splitting groups into smaller reads when needed; a single group that cannot fit is refused.
7. **Warning:** `ROUTE_CHOSEN` names each step with its direction and the rule that chose the route; a route with a turn spells the whole path out and says what a label counts, for example "each promotion counts every sale linked to it, so a sale linked to two promotions counts toward both".
8. **Tests:** failing first, `test_routes_in_any_direction.py` and `RoutesInAnyDirectionTest.java`, the three shapes and a hub case (a bridge beside a shared parent through `countries`), labels against a direct pandas computation, on frames, DuckDB and SQLite.
   The generated suite gains a bridge topology and a hub; its oracle's route search is rewritten from points 2 to 5, and its known entries for these shapes go.

## Changed from 2.0.1rc1 (never released)

- A shared parent is now searched beside a bridge, and the shorter wins; 2.0.1rc1 found only the shared parent.
- A named link is followed through a route of any kind; 2.0.1rc1 fell back to the entity's table where the route to the link's table was not upward.

## Not changed from 2.0.0

- A route of one upward link retains its route choice. The arithmetic and
  dated-route cutoff corrections in the changelog can still change labels.
