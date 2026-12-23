# Ambiguous links

Where several routes can be followed, a query now writes its path; `via` and the choice by rows reached are removed (`path-choice.md`).
Two links between the same two tables are refused without a path, and the message lists one for each link.
After `FOR EACH` a link, a condition on another column of the link's table is refused, as for a table of values; it has no member filter.
Where this page says otherwise, those hold.

Status: approved; implemented.
The validated query carries the named link and its member filter (format 6); the warnings that a link was not used, not followed, or cannot choose among routes sharing their last link are `ROUTE_CHOSEN` sentences (contract 81).

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another.
Refuse only when there is no answer at all.

## Problem

A table can link to the same table more than once, for example `orders.BillToAddressID` and `orders.ShipToAddressID` both pointing at `addresses`.
For `COUNT(orders.*, 0, 30, days) FOR EACH addresses.AddressID`, the labels could follow either link.
Graphs are often assembled by an agent, so the caller may not know the ambiguity exists.

## What we know

- The model and NIM already handle this graph: each foreign key is its own edge type, so the fix is in the client only.
- Guessing silently is unsafe: with the check bypassed, labels matched bill-to on 1,000 of 1,000 rows and ship-to on 832 of 1,000.
- Counting through any link (the union) answers the wrong question for `follows` and breaks for self-links such as `employees.manager_id`.
- Fix A (`aggregation-along-a-chain.md`) already enumerates routes link by link, applies the tie rules, warns with `ROUTE_CHOSEN`, and carries the chosen route to the labels.
- The latent `fetched` bug (keyed by table name) is already fixed: reads are keyed by route (`materialize.rs:5041-5058`, `sdm-engine/src/graph.rs:55`).

## Decision

No public API change: no new grammar, options, error types or tables.

1. **Resolving `FOR EACH T.c`.** `sdm-pql` resolves the column once, before route enumeration, in this order:
   - (a) `c` is `T`'s primary key: today's meaning, also when `c` is both key and link.
   - (b) else `c` is a single-column foreign key: the entity table is the referenced table, the entity column its referenced key, and the labels follow that link and no other.
   - (c) else `c` becomes fix B's value table (`per-value-entities.md`); a link to a non-unique column is case (c) too.
2. **Where the resolution lives.** The validated query's `entity` (`sdm-contract/src/pql.rs:35`) carries the resolved entity table and column, plus the named link.
   - Every check that reads the raw entity node (`predictive_query.rs:174-193` and `:340-380`, `time_range.rs`) reads the resolved one, so it sees the referenced table.
   - `sdm-core` needs no change: it reads the carried route as for fix A.
   - This changes the internal validated-query format, which is versioned and hash-locked (`sdm-contract/src/pql.rs:27`): bump its version and regenerate the schema. No public API change.
3. **Routes for a named link `L` from `T` to `P`.** Routes run from the target table up to `T`, then take `L`.
   - The tie rules of fix A choose among those prefixes, and fix A's warning applies when there is more than one.
   - When the target table is `T` itself, the prefix is the empty route, so the route is `[L]` alone; `routes(employees, employees)` must not return `[manager_id]` as a prefix, which would count grand-reports.
   - Build it as `routes(target, T)` followed by `L`; the walk in `join.rs:231-256` needs no change. For a self-link: `tasks` -> `employees` by `assignee_id`, then `manager_id`.
   - When the target is on the referenced table `P` itself (`PREDICT addresses.col FOR EACH orders.ShipToAddressID`), `L` does not apply: answer as `FOR EACH P.<key>` and warn that the link was not used.
   - When no route reaches `T` but one reaches `P`, take the unnamed route to `P` by fix A's rules and warn that `L` could not be followed.
   - Refuse only when no route reaches `T` or `P`: there is no answer.
4. **Unnamed links: pick and warn,** with fix A's rules (fewest links, clearly higher coverage, plain name, alphabetical).
   - When the tied routes differ at the last link, the warning offers `FOR EACH <table>.<link column>` naming an alternative last link, never the chosen one (today `routes.rs:374-377` names the chosen link; it changes to the first alternative that differs there).
   - When the tied routes share the last link and differ only before it, `FOR EACH` cannot choose between them; the warning says the tie rules decided and gives the existing schema-level remedy: leave the unwanted link out of the schema for that request, which is no API change.

## A column of another table (step 5)

A static target, or a filter's column, of a table reached by more than one route up is read along the route the rules that read the schema alone choose (fewest links, fewest role links, then link columns in order), and warned of with `ROUTE_CHOSEN` (`reference_route_chosen`), naming the route read, every route found and the schema-level remedy.
The refusal `PQL_JOIN_AMBIGUOUS_FOREIGN_KEY`, which asked the caller to drop all but one of the links, is gone.

## Not doing

- Union of links, or a pick without a warning.
- Role tables (one copy of a table per link): slow, user-invisible tables that multiply with each link.
- A per-request option naming the route: an API change.
- Composite links (several columns): deferred to fix D.

## Edge cases

- **Self-link** (`FOR EACH employees.manager_id`): counts direct reports only; every `employees` row is an entity, so one that no row names as manager gets 0; the model sees the same graph, with the `manager_id` edge as its first hop and no extra hop.
- **Null link values:** such rows reach no entity, as in fix A, with no new warning code. Rows that fix B's member filter nulled are not null links.
- **Equal links:** an order whose bill-to and ship-to are equal counts once under either link.
- **`WHERE` on the linking table's own columns** (`orders.status` with `FOR EACH orders.ShipToAddressID`): read as fix B's member filter, so it filters which `orders` rows count toward each address, not which addresses are predicted.
- **Route cap:** the client's six-link limit holds, so the warning's route list stays small.

## Tests

Python `test_ambiguous_links.py` and Java `AmbiguousLinksTest.java`, the same cases:
- `FOR EACH orders.ShipToAddressID` and `FOR EACH orders.BillToAddressID`: labels equal a direct computation for each link.
- Precedence: a primary key that is also a link keeps today's meaning; a link to a non-unique column gives a value table.
- A two-hop target (`details` -> `orders` -> `addresses`) with a named link: the prefix tie rules decide.
- No route to the link's table: refused, naming both tables and the link.
- Self-link: direct reports only, an employee with none labelled 0, never grand-reports.
- Unnamed links: each tie rule deciding in turn; the warning offers an alternative last link, not the chosen one.
- Routes differing only before the last link: the warning names the tie rule and the schema-level remedy, and offers no `FOR EACH` form.
- Null link values: those rows reach no entity, and filtered rows are not counted as null links.
- A `WHERE` on `orders.status` with a named link: labels equal a direct filtered computation.
- The resolved entity in `predictive_query.rs` and `time_range.rs` checks: a time range on the referenced table is checked against it.
