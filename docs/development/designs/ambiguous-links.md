# Ambiguous links

Status: proposed, not implemented.

Principle (owner, 1 Dec): when the graph allows several answers, pick the best by fixed rules and warn, naming the choice, the alternatives and how to choose another. Refuse only when there is no answer at all.

## Problem

A table can link to the same table more than once, for example `orders.BillToAddressID` and `orders.ShipToAddressID` both pointing at `addresses`.
For `COUNT(orders.*, 0, 30, days) FOR EACH addresses.AddressID`, the client cannot tell which link the labels should follow.
With several such links, or such links at several hops, the number of possible routes multiplies.
Graphs are often assembled by an agent, so the caller may not know the ambiguity exists.

## What we know

- The model and NIM already handle this graph: each foreign key is its own edge type. No change is needed there.
- The model never sees the PQL. The client computes the labels, so the fix belongs in the client: the sdm-pql validator and the sdm-core materializer.
- 2.0 refuses only queries whose target crosses the ambiguous pair. Other queries on the same schema work, with both links in the graph.
- Guessing is unsafe. With the check bypassed, the labels silently followed one link: they matched bill-to on 1,000 of 1,000 rows and ship-to on 832 of 1,000.
- Counting rows through any link (the union) is also unsafe. It answers the wrong question for `follows` (followers plus followees), and it breaks for self-links such as `employees.manager_id`.
- Today's error is a long paragraph ending in a line of Python, and it shows how to keep only one of the two links.

## Decision

No API change: no new grammar, options, error types or tables.

1. **One route: follow it.** When exactly one shortest route of child-to-parent links joins the target table to the entity, use it. This is shared with the chain-of-links fix.
2. **Name the link as the entity.** `FOR EACH orders.ShipToAddressID` means the `addresses` rows reached through that link. The entity table is `addresses`, and the labels follow that link and no other. Both links stay in the graph. The same works for self-links, such as `FOR EACH employees.manager_id`.
3. **Otherwise pick deterministically and warn.** Use the same rules as `aggregation-along-a-chain.md`: fewest links, then clearly higher coverage, then the plain name, then alphabetical. The warning names the link used and the rule that decided, lists every candidate (capped at 10), and gives the `FOR EACH <table>.<link column>` form that chooses one. It goes through the existing warning channel, with the candidates as structured data where that channel allows. No refusal, so an agent-built query always runs, and the agent can rerun with the named link if the choice was wrong.

## Not doing

- Union of links. Picking a link silently, without a warning.
- Role tables (copies of a table, one per link): they are slow to build, they add tables the user never defined, and they multiply with each extra link.
- A per-request option naming the route: it would be an API change.

## Edge cases

- An order whose bill-to and ship-to are equal counts once under either link.
- A null link value means that row reaches no entity. Report the count of such rows, never drop them silently.
- Routes are capped by the client's existing six-hop limit, so the list in the warning stays small.
- Fix the latent bug while here: `fetched` is keyed by table name and must be keyed by (table, link).

## Tests

- Two links: each tie rule deciding in turn, and a warning naming both links and the deciding rule, in Python and Java.
- `FOR EACH orders.ShipToAddressID` and `FOR EACH orders.BillToAddressID`: labels match a direct computation for each link.
- A self-link and a four-link table.
- A two-hop route with ambiguity at the first hop: deterministic pick, and a warning listing both routes.
