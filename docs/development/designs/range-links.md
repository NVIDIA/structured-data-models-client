# Range links (B26)

Status: not built yet. Decided by the owner on 4 Dec: the name `with_range_link`; both ends count, as in `BETWEEN`, with no option for now; an empty start or end means open on that side; text dates only when declared as times, other text refused; the in-memory fallback for Sources without `neighbors` streams in pieces too.
Read at `origin/sdmc-fixes` 0f8ed2f10; line numbers are at that commit.

Principle (owner, 1 Dec): pick the best answer by fixed rules and warn; refuse only when there is no answer.

## Problem

`sales(sale_id, customer_id, order_date, amount)` and `promotions(promotion_id, start_date, end_date, discount)` relate only by `sales.order_date BETWEEN promotions.start_date AND promotions.end_date`.
No column holds the other's key and there is no bridge table, so today the client finds no link and refuses the query.
A bridge table of `(sale_id, promotion_id)` pairs built by the user answers correctly (`routes-in-any-direction.md`, the partner's `promotions <- sale_promotions -> sales`).
The customer may not be allowed to create tables or views, and their Source may be a custom Python or Java class that is not SQL: `describe` and `scan` only, optional requests, and the value filters it declares (`Compare`, `In`, `IsNull`, `AnyOf`, `AllOf`, `HasRows`; `sdm-contract/src/data.rs:681-726`).

## Definitions

- **Range link**: a declared relation between a *source* table and a *target* table whose target side is a range `[start, end]` and whose source side is a point `p` or a range `[s, e]`.
- **Pair**: a (source row, target row) such that the point lies in the range, or the two ranges overlap, under the link's `closed` rule.
  A point is the range `[p, p]`, so one test covers both: `max(starts) <= min(ends)`, with `<` in place of `<=` at an open end.
- **Bridge**: a hidden table, one row per pair, named by a new `names::range_table` (hex of both ends, like `names::value_table`, `names.rs:102`).
  Its key is the pair folded into one hidden column by the composite-key fold (`composite-keys.md`, point 3).
  It has two ordinary child-to-parent links, to the source key and to the target key, and one hidden time column.
- **Pair time**: `max(overlap start, source row's time, target row's time)`, leaving out a side with no time column.
  For a point it is `max(p, the promotion's own time)`; since `p >= start`, it is usually `p`.
- **Frontier**: the rows one hop of a run holds on one side, each with its example's anchor.

## Invariants

1. **Same answer as the user's bridge.**
   Every label, context row and warning equals what the run gives on a materialized bridge with the pair time as its time column.
   This is the test oracle.
2. **Each row once per entity** (`routes-in-any-direction.md`, point 5): a sale in two promotions counts in full toward each.
3. **Nothing after the anchor.**
   A pair is in a context only if its pair time is at or before the anchor; this hides a promotion created after the anchor when promotions has a time column.
   Membership itself never leaks: a sale at `t <= anchor` lies in `[start, end]` whatever the end is once `end > anchor`.
   Range end values after the anchor are masked in the payload as end-time columns are (`mask_future_end_times`, `materialize.rs:1266`).
4. **Filters only widen.**
   Every filter the client sends selects a superset of the true matches; the client checks every row exactly, so a Source returning extra rows costs reads, never answers.
5. **Never the whole bridge.**
   A run computes pairs only for its frontier rows; the full bridge is never built, stored or held.
6. **Bounded memory, from existing settings.**
   Held state per hop is one page of the answer plus `frontier x per_seed` pairs; both limits already exist (below).
   No new numeric threshold is introduced.
7. **One definition, every path.**
   One join kernel in `sdm-engine` serves frames, built-in SQL sources and host Sources; built-in sources only push the same filters down.

## API (public addition; needs owner approval)

Python, beside `Relationship`:

```python
from sdm_client import RangeLink

schema = schema.with_range_link(RangeLink(
    source_table='sales', source_columns='order_date',
    target_table='promotions', target_columns=('start_date', 'end_date'),
    closed='both',  # 'both' (default, as BETWEEN), 'left', 'right', 'neither'
))
schema.range_links          # tuple[RangeLink, ...]
schema.without_range_link(link)
```

Java, the same shape:

```java
schema = schema.withRangeLink(new RangeLink(
    "sales", List.of("order_date"), "promotions", List.of("start_date", "end_date"), RangeClosed.BOTH));
schema.rangeLinks();
schema.withoutRangeLink(link);
```

- The names follow `Relationship` (`source_table`, `target_table`); `*_columns` is one column or two, as `primary_key` is `str | Sequence[str]` in Python and a `List` in Java.
- `target_columns` is always two columns; `source_columns` is one (point in range) or two (range overlap).
- `closed` applies to every range of the link.
- A null start is unbounded below and a null end unbounded above (a promotion still running); a null point joins nothing.
  When the start or end column is nullable, schema build warns once with that reading.
- A range whose start is after its end joins nothing.
- Types: points and bounds must be one family, read as the run already reads a time column for windows.
  Dates and timestamps compare as times, a date at its midnight; a zoned timestamp is its UTC instant, a zone-less one and a date are wall clock (`Window.source_type`, `data.rs:1029`); mixing zoned with zone-less warns, naming the reading.
  Integers and decimals compare as exact numbers; floats compare as doubles and `NaN` joins nothing.
- Refused, each by name: text or boolean columns (collations differ between Sources and the client); a side with no key (a pair has no row to point at; the message names `with_primary_key`); a column missing or of another family.
- A table may be linked to itself; a row is never paired with itself.
- Persisted with the schema (pickle, `writeTo`, copy); an old pickle loads with none (owner's backward-compatible saved requests rule).
- The printout and `link_report` list it as `sales.order_date in promotions.[start_date, end_date]`; no hidden name is ever shown.

Not added: inference of range links (no unambiguous rule), and any option on `from_source`; one `with_range_link` call is the whole surface.

## Semantics in queries

- **Routes.** The bridge is an ordinary bridge to route search: `promotions <- bridge -> sales` is the existing "down then up" kind (`routes-in-any-direction.md`, point 2).
  Like a pass through a table of values, a pass through the bridge counts as one link toward `MOST_LINKS` (`sdm-plan/src/search.rs:23`), since it stands for one declared link.
  Tie rules and `ROUTE_CHOSEN` name it by its real columns; a range link and a user bridge between the same tables are two routes, chosen by the existing rules.
- **Composition.** It composes like any link: `FOR EACH customers` over `promotions.discount` reads `customers <- sales <-> promotions`; `WHERE` on either table filters rows as on any table.
- **Labels.** The window applies to the aggregated table's rows alone, as for every route; pairs are not time-cut for labels.
  `PREDICT COUNT(sales.*, 0, 30, days) FOR EACH promotions.promotion_id` counts sales in `(anchor, anchor + 30d]` inside the promotion's range.
- **Hops.** The model sees the bridge as a table, so a context through a range link is one graph hop deeper.
  As for value entities (`per-value-entities.md`, point 6), the run asks the model for one more hop within its cap of 6, and an explicit `num_neighbors` list gets its entry repeated for the bridge, with the same warnings.
- **Kumo side.** The model payload carries only sampled rows and their links (`payload::build`, `materialize.rs:5077`; `Walk::walked`, `subgraph.rs:678`).
  The bridge reaches it as one more sampled table with two foreign keys, the shape a many-to-many link already has, so nothing is materialized beyond the sampled pairs.
  KumoRFM builds a bounded context per request; whole-graph training on DiskGraph would need the full bridge, but that is not this client's path.

## Execution, per hop

The context walk visits a table and reads each link touching it (`subgraph.rs:349-626`): lookups up, `Neighbors` down with `per_seed` from `num_neighbors` (`RunMode::all_neighbors`, `sdm-request/src/options.rs:1011`: Fast 32, 32, 8, 8, 4, 4; Best 64, 64, 8, 8, 4, 4).
A range link adds one visit kind, in both directions, which returns bridge rows and far rows together.

1. **Frontier.**
   Range to points (visiting promotions): each reached promotion and example gives `[start, min(end, anchor)]`.
   Points to ranges (visiting sales): each reached sale and example gives the point `p` with its anchor.
2. **Filters**, built from the kinds the Source declares (`Capabilities.filters`), always a superset:
   - with `AnyOf`, `AllOf` and `Compare`, range to points: the frontier's windows sorted and merged into disjoint intervals (exact, no tolerance), sent as `AnyOf(AllOf(Compare(p >= lo), Compare(p <= hi)), ...)`;
   - points to ranges: one disjunct per distinct point, `AllOf(Compare(start <= p), AnyOf(Compare(end >= p), IsNull(end)))`; overlap uses `start <= e` and `end >= s`;
   - with `Compare` only: the envelope of the frontier as top-level conjuncts, dropping a bound on a nullable column unless `IsNull` and `AnyOf` are declared;
   - with none: no filter; the table is streamed once per hop for the whole frontier, never once per seed;
   - an open end (`closed`) uses `Lt`/`Gt`; a date column against a timestamp bound is compared at the widened day, so nothing is dropped.
3. **Request size.**
   A frontier is split as seeds are split, by `max_keys_per_request` (`data.rs:1735`, applied in `sdm-data/src/parts.rs:26`), counting disjuncts as keys; `None` sends one request.
   The fold state (below) is held under the run's memory budget (`Budget`, `run.rs:985`, used by `windowed_rows`, `materialize.rs:6939-6955`); past it, the frontier is halved as label groups are (`materialize.rs:6163-6172`).
4. **Streamed fold.** New in the run loop.
   Today every answer is concatenated before use (`run.rs:1232-1283`, `one_batch` at `materialize.rs:1238`, `concat_batches` at `fallback.rs:195`).
   A range hop instead hands each page to the kernel and drops it: sort the page by the far coordinate, binary-search each frontier interval (or each far range against the sorted points), and merge matches into a per-seed top-`per_seed` accumulator.
   The order is the walk's tie break: pair time descending, then key (`tie_break`, `sdm-engine/src/sample.rs:410`).
   Pair expansion inside one page is chunked to the page's row count, so one range covering every row never expands at once.
   A Source answering one huge table is sliced into views of it, without copies.
5. **Exact check.** The kernel applies `closed`, nulls, the anchor and the far side's own time column, so the declared filters only decide how much is read.
6. **Far rows and bridge rows.** The far table's feature columns are read in the same scan, so no second lookup is needed; bridge rows are made from the pairs kept, keyed by the fold and timed by the pair time.

**One range covering millions of rows.** Memory stays `per_seed` rows for that seed.
Reads are the matching rows, streamed once.
When the Source declares `count_rows` and `time_bounds` and `Compare`, the hop first reads only the newest slice of each window, sized by the walk's existing lookback rule (`subgraph.rs:567-606`), and widens a slice by doubling only for seeds that got fewer than `per_seed` rows.
This is exact: every row outside a slice is older than every row in it.

**Labels.** The label step path (`Labelling::read`, `materialize.rs:6120`; `step_rows`, `windowed_rows`) gains the range step, reading each far row once over the union of the examples' windows (`routes-in-any-direction.md`, point 6).
For `COUNT`, `SUM`, `MIN`, `MAX` and `AVG` the pages are folded into per-example totals, so no rows are held; the first four are the exact set `PathTotals` already defines (`PathAggregation`, `data.rs:1284`), and `AVG` is their sum over their count.
Other aggregations hold the reached rows under the same budget, with halving and the named `StepTooLarge` refusal (`materialize.rs:6581`), as every link does today.
`count_rows` is not used for labels: a Source may apply filters loosely, so its count is not exact.

**In memory (frames).** Tables are held already (`frames.rs:342`); the same kernel runs over each table sorted once per run.

**Built-in SQL sources.** They declare every filter kind (`duckdb.rs:335`, `sqlite.rs:258`, `postgres.rs:189`, `snowflake.rs:136`, `databricks.rs:143`), so they render the same `Scan` filters with no new SQL and no other meaning.

**Cost model**, per hop and range link:
- requests: one streamed scan per frontier chunk (one chunk unless `max_keys_per_request` or the budget splits it);
- rows read: those matching the merged windows when filters are declared, the far table once when none are, `~per_seed / rate` per seed with the slice reads;
- memory: one page plus `frontier x per_seed` kept pairs, independent of table size;
- CPU: `O(page log page + frontier log page)` per page.
When a hop streams a whole table, the run's explanation says so and names the filter kinds that would avoid it, as the per-value `Scan` fallback does.

### Measured (prototype)

A NumPy model of steps 4 and 5 against a generator Source, frontier 1,000 promotions (or 10,000 sales), `per_seed` 64, pages of 1,048,576 rows, checked equal to brute force on 2 million rows.
The prototype script was a throwaway NumPy model and is not kept.

| Hop | Far rows streamed | Peak RSS | Holding the far table |
| --- | ---: | ---: | ---: |
| ranges to points, no filters, one promotion spanning all time | 10,000,000 | 137 MB | 240 MB |
| ranges to points, no filters, one promotion spanning all time | 100,000,000 | 175 MB | 2,400 MB |
| ranges to points, merged-interval filters | 89,006,809 of 100,000,000 | 201 MB | 2,400 MB |
| points to ranges, 83 million pairs found, 640,000 kept | 1,000,000 | 404 MB | 24 MB |

Peak memory follows the page and the frontier, not the table; the points-to-ranges peak is the chunked pair expansion of one full page.
`Holding the far table` counts three 8-byte columns only.

## Where it lives

- Python `schema.py` (`RangeLink`, `with_range_link`, `without_range_link`, `range_links`), `__init__.py`, `_rust/refine.py`; Java `RangeLink.java`, `RangeClosed.java`, `Schema.java` (methods, `equals`, `hashCode`).
- `sdm-contract`: `ops` held schema and description gain `range_links`; `graph.rs` `SchemaGraph.range_tables`; `names::range_table`; new warning and refusal sentences; `data.rs` unchanged.
- `sdm-schema`: `edit.rs` checks; `graph.rs::with_hidden` adds the bridges beside `value_tables`; `held.rs` persistence.
- `sdm-plan`/`sdm-pql`: the one-link count for a bridge pass; route warnings.
- `sdm-engine`: new `ranges.rs`, the interval merge, the join kernel over Arrow arrays and the top-k accumulator, used by frames and Sources.
- `sdm-core`: new `materialize/ranges.rs` (filters by declared kinds, frontier split, slice widening); `subgraph.rs` visit; the label step; a page-fold consumer in `run.rs`; range ends in `mask_future_end_times`.
- `sdm-sql`: nothing.
- The page-fold consumer should also serve the existing `Neighbors` fallback (`fallback.rs:510`), which today holds the whole scan; that makes key links on scan-only Sources bounded too.

## Tests

Every case compares with the user-built bridge (invariant 1), in Python and Java, on frames, DuckDB, SQLite, a describe-and-scan Source declaring no filters, and one declaring `Compare`, `AnyOf`, `AllOf`, `IsNull`.
- Boundaries for each `closed`; null start, null end, null point; start after end; overlapping promotions counted toward each.
- Date against timestamp, zoned against zone-less (warned), exact decimals, `NaN`.
- Anchors: a promotion created after the anchor is hidden; an end after the anchor is masked; a sale after the anchor is absent.
- Range overlap (subscriptions overlapping promotions); a table linked to itself.
- Composition: `customers <- sales <-> promotions` both ways, `WHERE` on each side, a range link beside a user bridge (route choice and warning).
- Labels: `COUNT`, `SUM`, `AVG`, `MIN`, `MAX` folded, `COUNT_DISTINCT` held; one promotion spanning every sale.
- Refusals: text column, keyless side, mixed families; each message names the link.
- Contract: a Source is never sent an undeclared kind, and a property test checks every sent filter selects a superset of the exact pairs.
- Kernel (Rust): random property tests against brute force; the accumulator never exceeds `per_seed` per seed.
- Memory: a generator Source of 10^8 sales (no filters, and with filters) runs a promotions prediction in a process whose memory limit is below the size of the sales table; peak memory at 10^8 is within a fixed margin of peak at 10^7.

## Alternatives

- **Require a user-built bridge.** Correct, but the customer may not be allowed to write; kept as the oracle and as the faster route where a bridge exists.
- **Build the full bridge up front.** Pairs can outnumber sales (overlapping promotions), it needs full scans of both tables, and a run uses only its frontier's pairs; rejected.
- **A new optional `range_join` request** (or `Neighbors` with a range window and no key), letting a Source return the top `per_seed` per range itself.
  Kept as an optional speed-up for later, only on a measured need, since it adds a public capability and a contract version; the design above is exact without it.
- **One scan per sampled range.** Requests grow with the frontier; rejected for batched `AnyOf`.
- **`count_rows` for labels.** Not exact under the "may return more" filter rule; rejected.
- **A hidden foreign key on sales.** Wrong when ranges overlap; rejected.
- **Bucketing dates into a table of days.** Breaks open ends and timestamps; rejected.
- **SQL text through derived relations or `with_sql_column`.** Not available on a non-SQL Source; rejected.

## Owner decisions

1. The public names (`RangeLink`, `with_range_link`, `closed`) and the `source`/`target` spelling.
2. Null start read as unbounded below (proposed), or as joining nothing.
3. Refusing text columns.
4. Also moving the existing `Neighbors` fallback onto the page-fold consumer (proposed).
