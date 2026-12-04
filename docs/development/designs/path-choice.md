# Path choice

Status: in progress (owner decision D1, 4 Dec).
Replaces the coverage rule in `aggregation-along-a-chain.md` and the by-name rule for columns in `ambiguous-links.md`.

## Problem

Two tables can be joined by more than one path.
Each path is a different question.
Today an aggregation picks the path whose link columns are most filled in, with a made-up 10-point margin.
A filter on the same tables picks the first path by name.
So the target and a filter can follow different paths, and there is no way to say which path you mean.

## Rule

1. The earlier kind wins, then the fewest links. Reach never overrides these.
2. Among paths still tied, take the one along which the most rows of the counted table reach an entity.
   We call this its reach. Equal reach: by name.
3. One path per pair of tables, used by the target and every filter.
4. When other paths were left, warn, and show the `via` value that picks each one.
5. `via` picks the path, by naming the link columns it must use.
   Python: `PredictiveQuery(text, schema, *, via=['orders.store_id'])`.
   Java: `PredictiveQuery.parse(text).via(List.of("orders.store_id"))`.
   The PQL text does not change.
   `via` stays on the query object; a request materialized with it already holds labels made with it, so a saved request needs nothing more.
6. A `via` that cannot be used is refused before any data is read, with one code, `PQL_VIA_NOT_USABLE`.
   This covers a column that is not a link, a link no path of the query uses, and two links no single path uses together.
   The message lists the link columns that would work.

Reach replaces the old coverage step and its 10-point margin; the step that preferred link columns named like their key is gone.

## Where each part lives

- Python and Java only carry `via` next to the query text.
  They never interpret it.
- `sdm-contract`: each call that carries a query also carries `via`.
- `sdm-plan` (no data): turns `via` into links, keeps only the paths that use them, and refuses a bad `via`.
- `sdm-core` (reads data): counts each candidate path's reach, only when there is more than one candidate.
  It uses existing requests only: it reads the two join columns of each table on the path.
  No SQL, so it works the same on every source.

## Invariants

- One path per pair of tables in a query.
- Data never changes a path's kind or length; with `via`, data changes nothing.
- Same data and query give the same path on every source.

## Tests

Each label is checked against pandas, on frames, DuckDB, Postgres, SQLite, `InMemorySource` and `PartnerLikeSource`.
- Promotions linked to products and to customers: the path most rows follow wins; `via` picks either.
- Many filled-in keys that point nowhere do not win.
- Order date vs ship date: the warning shows the `via` for the other one.
- A target and a filter on the same tables follow the same path.
- A path of an earlier kind, or with fewer links, wins whatever the reach.
- Exact reach tie: by name.
- Bad `via` values are refused with `PQL_VIA_NOT_USABLE`, before reading data.
- `via` stays on the query (Python and Java).
- Java gives the same path and labels as Python.
