# Changelog

Kept in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) shape, and
versioned by [semantic versioning](https://semver.org) as
[`docs/reference/stability.md`](docs/reference/stability.md) defines it for
these packages. The three Python distributions share one version.

## Unreleased

### Compatibility with 2.0.0

- The release candidate is `2.1.0rc1`. New public options and behavior changes
  require a minor release under the compatibility policy.
- Public Python exports remain available. Additions include `via`, `window_on`,
  `context_indices`, `timestamp_formats`, `Column.timestamp_format`,
  `Schema.with_unique_relationship`, `Schema.static_range_labels`, `StaticRangeTarget`, and optional Source capabilities for
  grouped relations, derived times and path totals. Existing Sources can leave
  these capabilities disabled and use bounded fallback reads.
- Context selection is independent of the entities being scored. Explicit
  `context_indices` must be eligible, labelled examples; scored answers are
  excluded when they would leak the target. Historical examples require a
  complete target window, and dated related rows must be available at each
  example's anchor. These corrections can change context rows and predictions.
- Date, timestamp and complete composite entity keys retain their original
  identities in results. Static categorical ID targets are accepted without
  exposing their answer-bearing links as features. The fixed client-side
  10-class check is removed; deployment class limits still apply at the model.
- Ranking accepts up to 200 distinct supplied candidates and more than 20 results;
  model-managed `top_k` remains limited to 20. Forecasts accept 1–10,000 steps.
  Entity lists intersect explicit scoring indices, so excluded indices no
  longer bypass the PQL entity selection. Unsupported ranking options are
  refused by name. Each ranking candidate and forecast step must fit one call.
- Query acceptance, selected routes and clocks, label arithmetic, warnings and
  some diagnostic codes change as detailed below. In particular, integer
  overflow and order-dependent float sums are corrected; labels are not
  promised to match 2.0.0 bit for bit.
- Native host/core contract versions 76–100 are internal matching-build
  versions, not model HTTP API versions. The generated `sdm_api` model types
  are unchanged. Saved request state now retains temporal/composite identity
  metadata locally; matching Python/Java bindings and native builds are
  required. This internal version change alone is not a public API removal.

### Changed

- `SDMClient.predict_candidates` and Java `SdmClient.predictCandidates` stream
  one candidate payload at a time. The default is 200 distinct candidates,
  explicitly adjustable up to 5,000, with a time budget and a one-million-score
  bound. Unranked temporal `LIST_DISTINCT` accepts an explicit selection
  threshold on this API. Independent binary scores select zero or more labels
  while unscorable values remain unknown. Ordinary materialization, PQL
  validation and sampling defaults are unchanged. See
  [candidate prediction](docs/reference/candidate-prediction.md) for call cost
  and limits.

- Static range labels calculate each promotion's sales total using explicit
  product keys, period bounds, timezone, overlap policy and confirmed history.
  Complete periods without sales yield zero. Incomplete periods and missing
  amounts are reported and excluded from training. The resulting examples use
  the existing static prediction path, with features cut off before outcomes begin.
- Multi-hop target aggregation rejects missing required links and missing bridge
  entries within target windows, even when a target `WHERE` excludes the affected
  event. Every required bridge edge must be valid. Explicitly allowed unlinked
  alternate keys and permitted incomplete or unmatched composite keys remain
  excluded from totals; later required links are still checked. Repeated paths
  count each event once per entity. This check applies only to the selected
  prediction target, preserving entity filters, ordinary single-hop relationships
  and graph sampling.
- Floating-point category IDs retain their original values in classification,
  saved requests and results. Numeric regression keeps its existing precision.
- Composite links report unmatched complete keys. Strict relationships sharing
  a target reuse its validated keys within the request, and recheck on the next request.

- **A window counts by one clock, and `window_on` picks it.**
  A window used to count by the aggregated table's own time alone: "top categories per customer" was refused because products have no purchase time, and with `products.created_at` it counted products created in the window that the customer ever bought.
  Now the clock is the time of the one table on the query's path from the entity to the target that has one, its own time column or one set in `time_columns`; the entity's own table never counts.
  Where it counts another table's rows (order items for products), each target row counts once.
  With no such table, or several, the query is refused and lists them (`PQL_TIME_TABLE_HAS_NO_TIME_COLUMN`, `PQL_TIME_WINDOW_SEVERAL_CLOCKS`).
  `PredictiveQuery(text, schema, window_on='orders')` in Python, and `PredictiveQuery.parse(text).windowOn("orders")` in Java, pick one (`PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE` when it is not on the path).
  A query with no windowed target or condition rejects `window_on`, including through Java's Tabular materialization paths. A static target with a windowed entity filter accepts a clock on that filter's path. Java retains `via` and `windowOn` when splitting or saving a request.
  A query whose target table and a parent on its path both have a time, which used to count by the target's own time, now asks which.
  Contract 90 carries `window_on` with the query, beside `via`.
- **`via` resolves parallel links; other competing routes use row coverage.**
  An aggregation used to pick the path whose link columns were most filled in, by a margin of 10 points, and a column read on another table the first path by name, so the target and a filter could follow different paths, and keys naming no row counted as reaching one.
  Parallel links between the same two tables, such as `messages.sender_id` and `messages.recipient_id` into `users`, require an explicit `via`; without one the query is refused as `PQL_JOIN_AMBIGUOUS_FOREIGN_KEY`, naming the alternatives.
  For other competing routes, among the paths of the first kind with the fewest links, the run follows the one along which the most rows of the counted table reach a row of the other, counted on the rows themselves with requests every source answers; equal counts fall to the first by name.
  One path serves the target and every filter on the same two tables.
  The warning names the path taken, every path found, and the `via` that picks each other one.
  `PredictiveQuery(text, schema, via=['promotions.product_id'])` in Python, and `PredictiveQuery.parse(text).via(List.of("promotions.product_id"))` in Java, name the link columns the paths must use; the PQL text is unchanged.
  A `via` that is not a link, that no path of the query uses, or whose links no one path uses together, is refused as `PQL_VIA_NOT_USABLE` before any row is read, naming the link columns the query's paths use.
  Contract 89 carries `via` with the query, and adds the warning `route_shared_parent_chosen`.
- **A built-in SQL source computes a time read through a link or from `YYYYMMDD` numbers itself.**
  DuckDB, Postgres, Snowflake and Databricks now read such a time as one more column of the table, the date its number names or the column its links lead to, joined in the source's own SQL, so a label's totals and windows are summed by the source as for a timestamp column of the table's own; the client no longer computes the time on the rows it reads there.
  On 5 million orders in DuckDB, 10,000 context examples took 13 s timed by `YYYYMMDD` numbers or through a link, and now take about 6.5 s, as a timestamp column does.
  A number naming no date is still no time, said as `TIME_VALUES_UNREAD`, now once for the table, counted over all its rows.
  A time read through a link requires a unique parent key. Repeated parent keys are rejected before labels or model inputs are prepared.
  SQLite, and a source of your own, compute the time on the rows read, as before; the labels are the same.
- **A query for each value of a column reads an entity filter on another table's column.**
  `FOR EACH orders.item WHERE users.segment = 'a'` was refused (`PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER`): each value reaches many users, through its orders.
  It now holds for a value some of whose orders, up to the example's anchor time, belong to such a user, as `COUNT(orders.* WHERE users.segment = 'a', -INF, 0, days) > 0` does, read along the same links; the client warns with `FILTER_CHOSE_EXAMPLES` (`filter_read_as_count`), naming that count.
  The rows counted are of the table the route turns at, where the column's own table has no time column; this holds for a key's entity too.
  A static target of such a column (`PREDICT users.age > 30 FOR EACH orders.item`) has no one value for each, and is refused naming the count to predict instead.
- **An entity filter on a column many rows hold for each entity means some such row.**
  `FOR EACH customers.customer_id WHERE orders.status = 'paid'` was refused (`PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER`): an order is one of many for its customer.
  It now holds for a customer some of whose orders up to the example's anchor time is paid, as `COUNT(orders.* WHERE orders.status = 'paid', -INF, 0, days) > 0` does, and the client warns with `FILTER_CHOSE_EXAMPLES` (`filter_read_as_count`), naming that count.
  Comparisons of the same table may repeat only side by side in one `AND` or one `OR`, with no `NOT` on or above them.
  In the `AND` one row meets them together: `orders.status = 'paid' AND orders.amount > 100` keeps a customer one of whose orders is both, never one with a paid order and another over 100, and the warning names the one count `COUNT(orders.* WHERE (orders.status = 'paid') AND (orders.amount > 100), -INF, 0, days) > 0`.
  The `OR` never shares a row, so `customers.segment = 'vip' OR orders.status = 'paid' OR orders.amount > 100` keeps a VIP with no orders whatever the order of its operands; a single `NOT orders.status = 'paid'` keeps a customer with no paid order, and a comparison of the customer's own row is read beside the count.
  Any other repeat, such as `orders.amount > 100 AND NOT orders.status = 'paid'` or `NOT (orders.status = 'paid' AND orders.amount > 100)`, is refused as `PQL_JOIN_REPEATED_TABLE_NEEDS_COUNT`, and the message gives both rewrites: one `COUNT(orders.* WHERE ...)` for one row meeting them together, and one count for each comparison.
  Contract 87 adds the warning.
  Where the query's target has no window, or the table has no time column, the filter is refused as before.
- **A ranking's filter, and a list or labels read along a chain of links, are answered.**
  `LIST_DISTINCT(t.c WHERE <filter>, ...) RANK TOP k` was refused (`ranking_filter`); each candidate's question now keeps the filter, `COUNT(t.* WHERE (<filter>) AND t.c = <candidate>, ...) > 0`.
  A list target, and labels alone (`labels()`), of rows reached along a chain of links or through a shared parent were refused as not built yet (`list_target_along_a_chain`, `labels_along_a_chain`); they are read along the route, as an aggregation's rows are.
- **A column of a table the entity's row reaches up links is read on it.**
  `PREDICT customers.segment FOR EACH orders.order_id`, a column of the table a link of the entity's table points at, was refused as an implicit join (`PQL_MODEL_NO_IMPLICIT_JOIN`), and the entity filter could name such a column one link up only.
  Both now read the column of any table the entity's row reaches by links up within six links, along the route the schema chooses, one value for each entity; the target's column is kept out of what the model reads.
  The column is read as its row is now, whatever the anchor time; the client warns of it in the entity filter and `ASSUMING` with `ROUTE_CHOSEN` (`reference_read_as_now`).
  Parallel links such as `orders.buyer` and `orders.seller` into `users` require `via`, as described above. Other competing reference routes are reported with `reference_route_chosen`. The blanket `PQL_MODEL_NO_IMPLICIT_JOIN` refusal is removed for supported scalar targets.
  A column many rows hold for one entity is refused as before.
- **An aggregation's filter reads a column of any table its rows reach up links.**
  `WHERE` inside an aggregation could name a column of a table one link up from the aggregated rows, and nothing further.
  It now names a column of any table the rows reach by links up within six links, such as `WHERE regions.name = 'EU'` on sales through their stores, along the route chosen by the schema alone: the fewest links, then the fewest role links, then the link columns in order.
  Each row reads one value, as a filter one link up did; one whose link on the way is null or names no row is not kept.
  Where more than one route up reaches the table, such as two links from sales into one table, the client warns with `ROUTE_CHOSEN` (`reference_route_chosen`), naming the route read and every route found; a filter one link up that is also reached by a longer route up now gives this warning too, and its labels are unchanged.
  A table reached only down a link, where one row may reach many, is refused as before.
  A filter whose table no route reaches is refused as `PQL_JOIN_MISSING_FOREIGN_KEY`, now worded as no route of foreign keys within six links.
  Each column is read with one request for each link, as before, on every source, sources of your own that answer only scans included.
  Contract 87 adds the warning.
- **Routes down, up and down again are followed.**
  An aggregation reaching the entity's table only through a bridge and then down to a child of the table it links, such as sales to a promotion's notes, was refused for want of a route.
  It is now followed, as the last kind of route, after two turns, and warned of as a route both ways.
  Every pair of tables reached by another kind of route before follows the same route as before.
- **A short context says where its examples were lost.**
  Where fewer than half the context examples asked for are collected, the old client's `CONTEXT_COVERAGE` warning, given once in a process, is now followed on every run by `CONTEXT_SHORT`.
  It counts the last draw's rows and candidate examples, and how many of those reach no row along the target's route (a link on the way is empty or names no row), have no answer in their window, or do not meet the query's conditions, then says why no larger draw followed: the source had no more rows, another draw would pass the rows one request's context may read, or `context_time_limit` was reached.
- **A ranking names the candidates no context example reaches.**
  Materializing a ranking now warns `CANDIDATES_WITHOUT_POSITIVES`, naming each candidate whose context holds no positive example, which `predict` leaves out of the ranking, unscored, as before.
  Before prediction starts, `RANKING_CALLS` reports the number of model calls after duplicate and unscorable candidates are removed. Python and Java use the same count.
  Contract 88 adds the two warnings.
- **A context draw checks for rows in the window along the whole route.**
  A query whose target has no answer over no rows (`AVG`, `MIN`, `MAX`), or whose condition counts rows in a window, sends the source the check that an entity has such rows, so the draw is of entities that may give an example.
  The check went only to an aggregated table one link below the entity; it now follows the route the label follows: through a shared parent, a bridge, two turns, and to a column's values where the source builds them.
  It is one `HasRows` per table on the route, each nested in the one before; a route that may spread an entity's rows over several rows on the way asks each table for one row, so the check may let more entities through than the query keeps, never fewer.
  A source of your own that declares `HasRows` is sent the nested form, which a source writing each nested filter as its own condition already answers.
  A sample the client draws in memory, for a source that declares no `sample_entities`, is no longer sent the check, which it cannot apply: it is drawn once over every anchor, as before the check existed, and the context report says nothing was filtered at the source.
  An entity filter on a column of a table the entity's row reaches up its links, such as `customers.segment` for each order, and a static target read there, are sent the same way: the entity's row reaching a row that meets the condition, or holds a value, nested along the links.
  A negated condition there is not sent, since an entity whose link is empty reads a null that meets it.
  Where a source applies some kinds of filter and not others, the parts of an `AND` it applies are sent without the rest, where the whole was left out before.
  Labels are unchanged.
- **Three refusals of questions that have an answer are gone.**
  A table's key can also be its time column, as a `dates` table keyed by its `YYYYMMDD` day is timed by it: the key stays the key, and the run reads a copy of it as the time.
  A column of the entity's row beside a windowed aggregation in the target (`COUNT(orders.*, 0, 30, days) > 0 AND users.segment = 'a'`) is read as it is now at every anchor, as an entity filter reads it, with a warning that a value changed since an anchor is seen in its label (`CONTEXT_LEAKS` when the request is gathered, `PQL_TIME_POTENTIAL_LEAKAGE` when the query is validated); it was refused with `PQL_TIME_MIXED_STATIC_AND_TEMPORAL`, which is gone.
  A ranking over more candidates than `sdm_client.decompose.MOST_PARTS` is asked, one call per candidate, as the caller chose; `MOST_PARTS` bounds a forecast's steps only, and Java, which could not raise it, ranks the same candidates as Python.
- **A column of whole numbers written `YYYYMMDD` can be a time column.**
  `time_columns={'sales': 'date_key'}` reads `20240301` as 1 March 2024; a number that is no calendar date (`20241301`, `0`) is no time, dropped and said as `TIME_VALUES_UNREAD`, as text that reads as no time is.
  The column keeps what it means otherwise, a key or a number, and the run reads the table as it reads a time through a link, computing the time on the rows each read returns; a window is sent with the read as bounds on the numbers, since `YYYYMMDD` orders as the dates it names, and a number naming no date is still no time.
  A decimal of no fraction (`DECIMAL(10, 0)`) holds such numbers too; one with a fraction is refused as before, naming the column.
  It was refused as a column that cannot mean a timestamp.
- **A table's time can be read through a link.**
  `time_columns={'orders': 'date_id.date'}` times each order by the `date` of the `dates` row its `date_id` points at, as a fact table keyed to a date dimension holds its time; the steps may chain (`order_id.date_id.date`), each a link up to its parent's key, so each row has one time.
  A spelling naming one such path, the column alone (`'date'`) or with its table (`'dates.date'`), is that path; the time is read through a link only where the table has no column of that name, and that is said (`TIME_COLUMNS_GUESSED`).
  A spelling naming several (`'date'` where an order has an order date and a ship date) is refused, `INVALID_REQUEST`, listing them.
  The schema keeps the path as the table's time column. A run reads such a table only as each read asks, with its key filter and every other condition the source takes, and computes the time on the rows returned, from the columns of the tables its links lead to, read once; the time's own conditions apply to those rows. So any source, one of your own that answers only `scan` included, is asked only for the columns it holds, and a large table is never read whole for its time.
  A table that names no time is still not given one.
- **A static target can keep its examples by a windowed entity filter.**
  `PREDICT users.age FOR EACH users.user_id WHERE COUNT(orders.*, -INF, 0, days) > 0` learns from the users who had ordered by each example's anchor, the age read as it is now.
  It was refused with `PQL_TIME_TEMPORAL_AGGREGATION_NOT_ALLOWED`, which is gone.
- **`COUNT_DISTINCT`, `FIRST` and `LAST` are answered.**
  Each aggregates the rows an entity's window holds, as every aggregation does: `COUNT_DISTINCT` counts their distinct values (0 with no row), and `FIRST` and `LAST` take the value of the earliest and the latest row (no label with no row).
  Of rows at the same time, `FIRST` takes the least value and `LAST` the greatest, so the label never depends on the order a source returns rows in.
  They read any column a model predicts: a number's `FIRST` or `LAST` is a regression, a category's or an ID's (a foreign key's too) a class of its values, and `COUNT_DISTINCT` is a count.
  `COUNT_DISTINCT` also reads free text and a timestamp column, since a count of distinct values is a count whatever the column holds.
  They were refused with `PQL_MODEL_UNSUPPORTED_AGGREGATION`, `PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN` or `PQL_TARGET_AGGREGATION_ON_FOREIGN_KEY`; the first and last of those codes are gone.
- **`FOR t.c IN (...)` narrows the entities `indices=` names.**
  Both name the entities to score, and the list was dropped in favour of `indices` without a word.
  The entities scored are now the indices the list names, as a `WHERE` filter keeps rows, and the indices it leaves out are said (`FILTER_CHOSE_EXAMPLES`), with how many and some of them; `FOR t.c = 1` is a list of one.
  Where the list names none of the indices, the request is refused, `INVALID_REQUEST`.
- **No context example for want of a label is said apart from no entity passing the filter.**
  Where entities were drawn, and kept by the entity filter, but none had a label at any anchor (an average, a minimum, a maximum, `FIRST` or `LAST` over windows that hold no row, or a static target that is null), the refusal said no entity passed the filter, or that the query was too restrictive.
  It now says that no entity drawn, or passing the filter, had a label, with the reasons a label is missing; "No entity passed" is said only where the filter kept none.
- **A ranking asked with `prediction_statistic=` or `lag_timesteps=` is refused by the option's name.**
  A ranking is ordered by how likely each candidate is, so it reports no statistic, and its own past is no feature of one candidate's question.
  `prediction_statistic=` was refused already, `lag_timesteps=` was taken and gave each candidate's question lags of its own; both are now refused, `INVALID_REQUEST`, saying "prediction_statistic doesn't apply to ranking queries" (or `lag_timesteps`).
- **An aggregation of a timestamp column is no longer refused for one source.**
  The rule refusing `MIN` or `MAX` of a timestamp with `PQL_TYPE_AGGREGATION_ON_TIMESTAMP_UNSUPPORTED`, written for one warehouse's list targets, was reached by no model the client serves.
  It and its code are gone; such a query is checked by the rules every aggregation takes.
- **A source of your own that declares `In` and `Compare` is read for the keys and times it is asked about.**
  Where a `Source` answers only `describe` and `scan`, the client answers a read of neighbours or a lookup in memory from a scan.
  That scan read the whole table; for a source declaring the `In` value filter, it now asks for the rows whose key is one the read is for (`KeyIn`, in parts at the source's keys per request) and, for a source declaring `Compare` and a read over a window, the rows within the widest window, a day wider each way (`TimeRange`).
  A source declaring neither is scanned whole, as before, so a source written to apply only `NotNull` keeps working unchanged; no scan the client answers in memory carries a filter kind the source does not declare.
  The time range is left out where the source declares a reading of text times and the column's declared type names no time.
  The client still keeps only each read's own rows, so labels and requests to the model are unchanged.
  The built-in SQL sources' scans now take a time range too.
- **Choosing among several routes counts rows, not distinct keys.**
  Where an aggregated table reaches the entity by more than one route, the client chooses by the share of each link's rows that hold a key.
  It counted that share with a key count, which also counted the link's distinct values, a full sort on a warehouse's largest tables that the choice never read.
  It now counts each table's rows and each link's rows holding a value, asked together, so the same route is chosen with the same warning.
- **Gathering labels stays within the memory the machine has.**
  Before reading an aggregated table's rows for the labels, the client now reads how much memory its process may still take: its control group's limit less its use where it runs under one, else the machine's available memory (`MemAvailable`), on Linux.
  The rows are held to that as they arrive, counting what the labels go on to hold for each row.
  Where they would pass it, the entities, or the shared parents they reach, are read in halves, each half's labels added up and its rows dropped before the next half is read, so the labels are the same as one read gives.
  Where the rows of a single entity or shared parent would pass it, the request is refused with `UNSUPPORTED_REQUEST` (rule `step_rows`), naming the table, the link it is read by and the memory, and suggesting a narrower link with `FOR EACH`, an entity filter, a shorter window, or more memory.
  On a platform with no `/proc`, nothing is read and the rows are read at once, as before.
- **A step up to a parent table is read by a lookup of its key.**
  Gathering labels along a route read each step up to a parent, such as from cards to their branch, as a read of neighbours by the parent's key.
  It now asks for the one row each key names, which a database answers by its key, and reads every row of a key only where the source's key repeats.
  Labels and warnings are unchanged.
- **A built-in database adds up exact labels along a join path in one statement.**
  On DuckDB, SQLite, Postgres, Snowflake and Databricks, a count, and a sum, smallest or largest value of integers, along a route of links was read one link at a time: the keys each step reached went back to the client and out again in the next statement, and the rows came back to be added up.
  The client now sends the whole route as one statement, and the database adds up each example's window with running totals over each entity's or shared parent's rows, sorted once, so only one number per example comes back.
  Float sums and averages, integer averages and decimals are read a link at a time and use the shared exact accumulator. Integer SQL totals are returned in exact parts and combined before conversion to the model's float32 label.
  The SQL optimization preserves the exact arithmetic described below; it does not promise the overflow or rounding behavior of 2.0.0.
  A Source without exact path-total support, frames, and routes through internal value tables are read a step at a time.
  Source-provided sum components must fit signed 64-bit integers. A wider out-of-range component is refused rather than treated as an empty sum. This path does not promise unbounded SQL group sizes.
- **Integer sums no longer wrap, and sums and means do not depend on row order.**
  In 2.0.0, an integer `SUM` used signed 64-bit wrapping arithmetic: `i64::MAX + 1` produced approximately `-9.22e18`. It now accumulates exactly and produces approximately `+9.22e18`, rounded once to the model's float32 label.
  `SUM` and `AVG` also accumulate float32-converted inputs exactly and round once, so cancellation and source row order can change labels relative to 2.0.0. Integer means use the exact sum divided by the count. This applies to frames, custom Sources and SQL paths alike.
  Finite totals outside the float32 model range are refused with a model-range error; intermediate sums may exceed that range and cancel back into it. `MIN` and `MAX` distinguish signed zero deterministically.
- **Gathering labels no longer copies a row for each example that takes it.**
  A row of the aggregated table that several examples' windows hold, such as a fact of a country many examples predict for, or every past fact under a window open to the past, was copied once for each of those examples before the labels were added up.
  Each row is now held once, sorted by time for each entity or shared parent, and each example's window is found in it by its two ends, so memory grows with the rows read rather than with the rows times the examples.
  This reduces memory without changing the exact label arithmetic described above. It does not restore the order-dependent sums from 2.0.0.
- **Labels through a shared parent hold each parent's keys once.**
  For a route through a shared parent, such as `facts -> accounts -> branches <- cards` with `FOR EACH cards.card_id`, gathering labels kept one entry for every card and every account under its branch.
  It now keeps the accounts once for each branch, which the cards of that branch share, so this part of the work grows with the accounts, not with the cards times the accounts.
  Labels, requests and warnings are unchanged.
- **The path each aggregation follows is worked out once.**
  Which links an aggregation's rows follow to the entity, and which tables of a column's values a query uses, are now found in one place, right after the query is read and before it is checked against the model.
  Validating a query, checking what the model is asked and gathering labels all read that one answer, where before each step found it again.
  Nothing a caller sees changes: the same queries are accepted and refused with the same messages, the same warnings are given, and the same data is read.
- **A refused query says what to ask instead, and never to train a new model.**
  The refusals of queries this client cannot answer no longer end in "train a new model", which no caller of a pretrained model can do.
  Where a refusal did not already say what to ask instead, it now ends with one plain sentence that does, for example "Compare text with = or IN." for text compared by order, or "Use the relational model, which ranks foreign keys." for a model that does not rank them.
  Codes, and the order refusals come in, are unchanged; only the message text of these refusals changed.
- **Entity IDs written with the wrong operator are told the query to write.**
  `FOR users.id = (1, 2)` and `FOR users.id IN 5` are not valid PQL, since `=` takes one ID and `IN` a list, and they stay refused with the same codes.
  The refusal now ends with the query to write instead, built from the caller's own column and IDs: "Write FOR users.id IN (1, 2) instead." or "Write FOR users.id = 5 instead."
- **`FOR t.c IN (...)` takes any number of entity IDs.**
  A list of more than 1,000 IDs was refused with `PQL_MODEL_ENTITY_ID_LIST_TOO_LONG`, though the list's length bounds nothing: the entities scored are the ones `indices=` names.
  Such a query is now answered, and the code is gone.
- **A SQLite column declared `BOOLEAN` is read as a boolean.**
  SQLite stores a boolean as 0 or 1, and a column declared `BOOLEAN` (or any type naming `BOOL`) was read as an integer, so `WHERE facts.flag = true` was refused: "facts.flag has type int but constant true has type bool".
  Such a column is now a boolean, its 0 read as false and any other number as true, so `facts.flag = true` is answered as on every other source.
  On such a column `facts.flag = 1` is now refused as comparing a boolean with a number, as it is elsewhere; write `= true`.
  A column declared `INTEGER` is still an integer, whatever it holds.
- **The Trino example sources answer `neighbors`, `time_bounds` and `column_ranges` themselves.**
  Each is one Trino query, and each gives exactly the answer the client's in-memory fallback gives, which their tests check by comparing the requests a query makes with and without them declared.
  The guide to your own source now describes the `neighbors` answer in full and has a section on making a source fast: what each optional request saves, with timings measured on one machine at 10 million rows (a query over several hops from 76 s to 37 s, a query over a column's values from 128 s to 40 s, against 25 s to 51 s on DuckDB).
- **Messages name the core's hidden tables and keys the same way everywhere.**
  A request's errors and warnings now name a table of a column's values as that column, `values of t.c`, as the query's diagnostics already did, and the query's diagnostics now name a key of several columns by its columns, `t.(a, b)`, as a request's errors already did.
  Before, each showed the internal name.
- **Every name starting with `__kumo_` is refused, tables and keys of several columns included.**
  A column named as the hidden column a key of several columns is folded into, such as `__kumo_key_61_62` for a key `(a, b)`, was taken for that hidden column: the request keyed its table by the caller's own values instead of the key's columns, without a word.
  Such a column, and a table named with the prefix, is now refused with the existing `reserved_name` refusal, which names it as written.
  The check now runs once, as a schema enters the core and before anything else is read of it: when a schema is built or edited, when a query is validated, and when a tabular or relational request reads it.
  So `Schema.from_data` with such a column is refused as it is built, where before the refusal came at the first relational request, and a tabular request or a query's validation, which did not check, now refuses it too.
  A column the wire names for its own (`instance_id`, `__kumo_anchor_time`) keeps its own refusal, which suggests a new name.
- **Aggregation along a chain of links.**
  An aggregation over a table more than one link away from the entity is now answered, where 1.0 refused it.
  For example, `PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.id` follows details to orders to territories.
  The client follows a route of child-to-parent foreign keys, up to six links, and reads the window off the aggregated table's own time column.
  Parallel links require `via`; other competing routes follow the row-coverage rules described above. The former 10-percentage-point non-null threshold no longer selects a route.
  The order the schema declares relationships in never decides.
  Coverage is counted once per request, by the source's key counts or from the tables in memory.
  Whenever more than one route exists, a `ROUTE_CHOSEN` warning names the route followed and the rule that chose it, and lists every route found, up to ten.
  A query that 1.0 answered along one link gets the same answer, now with that warning where a longer route also exists.
  A table with two foreign keys into the same parent is accepted when `via` chooses the intended link.
  A row whose key is null at any step reaches no entity, and a row reached twice counts once.
  A ranking with `candidates=` is answered along a chain, since it asks one count per candidate.
  List-valued targets and `PredictiveQuery.labels` are also supported along a chain.
- **Routes that step down a link, and many-to-many.**
  An aggregation now follows a route that goes down a link as well as up, where 2.0.0 refused it: through a bridge table, `PREDICT SUM(sales.amount, 0, 30, days) FOR EACH promotions.promotion_id` with `sale_promotions` linking sales to promotions; a link to a repeated column inside a longer route; and the values of a column of a table reached through a shared parent.
  An entity's label aggregates the set of rows the route joins to it: each row counts once per entity and may count toward several, so a sale in two promotions counts toward both, and a sale reaching a category through two of its products counts once.
  Routes are searched by their turns: up only first, then down only, then one turn (a shared parent or a bridge, the shorter winning), then up, down and up; a link to a repeated column counts as one step.
  A route that goes down a link always warns, spelling the route out and offering its last link as the entity, `FOR EACH sale_promotions.promotion_id`, to keep it as the schema grows.
- **A filter on a column of the table a link points at.**
  `PREDICT SUM(sales.amount WHERE products.color = 'Red', 0, 30, days) FOR EACH customers.customer_id` is now answered, where 2.0.0 refused it as an implicit join: the client reads each sale's product color and keeps the red ones; a sale with no product, or one naming no product, is not kept.
  The same holds inside an entity filter, `WHERE COUNT(sales.* WHERE products.color = 'Red', -INF, 0, days) > 0`.
  A scalar target such as `PREDICT users.age FOR EACH orders.order_id` is also supported when each order reaches one user along the selected parent route. A target with multiple values per entity still needs an explicit aggregation.
- **A one-to-one extension table.**
  A table whose key is also its link to the table it extends, such as `customer_details.customer_id` pointing at `customers.customer_id`, is now followed like any other link, where 2.0.0 refused every query on such a schema; the request writes the link as a copy of the key.
  The declared link says which table extends which, so both tables are entities: `FOR EACH customer_details.customer_id` gets the sales of the customer it extends.
- **A ranking of candidates keeps any number of them.**
  `RANK TOP k` and `top_k` were capped at 20; with `candidates=` the client ranks the candidates itself, so `k` is any number of them, and a `k` past the candidates ranks them all.
- **Aggregation through a shared parent.**
  Where no route of foreign keys goes only upward from the aggregated table to the entity, an aggregation whose table and entity both point up at a shared parent is now answered, where 1.0 refused it.
  For example, with `cards.customer_id` and `transactions.customer_id` both pointing at `customers`, `PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id` gives each card the total of its customer's transactions, so two cards of one customer get the same label.
  A route going only upward always wins; among shared parents the nearest wins, by fewest links over the whole route, up to six, and then the rules above.
  The window applies to the aggregated table alone, not to the entity's own time column.
  A card whose customer is null, or names no customer, gets no label rather than 0.
  A `ROUTE_CHOSEN` warning is always given: it names the shared parent, says what each label counts, counts the entity rows left without a label, and lists every route found.
  Adding a direct link later, such as `transactions.card_id`, switches the labels to that upward route and changes what they count.
  A ranking with `candidates=` is answered through a shared parent, since it asks one count per candidate.
  List-valued targets and `PredictiveQuery.labels` are also supported through a shared parent.
- **A link named as the entity.**
  `FOR EACH orders.ship_to_address_id`, where the column is a single-column foreign key, now predicts for the rows it refers to, `addresses`, and the labels follow that link and no other, where 1.0 refused the column as not a key.
  A table further away follows a route up to `orders`, chosen by the rules above, and then the link; for a link from a table to itself, such as `FOR EACH employees.manager_id`, each manager counts the rows of its direct reports only.
  A `WHERE` on another column of `orders` chooses which orders reach an address through the link, as for a table of values: a built-in SQL source reads the link column through the condition in SQL where the condition can be written exactly, and any other source reads the table in memory; a condition mixing `orders` and the entity in one `OR` or `NOT` is read at the entity's level, with a warning.
  Where the query reads nothing through the link, or a table it aggregates does not reach `orders`, the link is set aside with a `ROUTE_CHOSEN` warning, and the query is answered as for `FOR EACH addresses.address_id`; only a table that reaches neither is refused.
  A primary key that is also a link keeps its meaning.
  Where routes are chosen among and differ at their last link, the warning now offers `FOR EACH <table>.<link column>` for another last link, never the one followed; where they share it, the warning says naming a link cannot choose, and to leave the unwanted links out of the schema for the request.
- **Keys of several columns.**
  A primary key of several columns, and a foreign key of several column pairs referring to one, are now kept and followed, where 1.0 dropped such a key at describe or refused it at materialize.
  DuckDB, SQLite, Postgres, Databricks and Snowflake catalogs, a caller's own source and frames in memory are read alike; Databricks now reads every key and foreign key whole, pairing foreign key columns by their place in the referenced key.
  A link between keys of several columns is kept privately and never listed in `Schema.relationships`, which still holds links of one column only; `link_report()` and `print_links()` show it by its real columns, such as `lines (offer_id, product_id) -> offers (offer_id, product_id)`, and building the schema says so in one `COMPOSITE_LINKS` warning.
  Such a link survives snapshots, copying and pickling and compares in Java's `Schema.equals`. Python's direct `Schema(tables, relationships)` constructor uses only the supplied relationships, including an empty list; it does not infer hidden compound links. Use a snapshot or copy to retain the existing compound links.
  Every part of a key folds exactly by its value, including floats, dates, timestamps and decimals. The time column may be part of a compound key or the entire primary key; a date or timestamp key is accepted, while a time of day without a date is not.
  A row missing any part of its key is dropped, and a foreign key missing any part links nothing.
  A link given to one column of such a key, from a table holding the key's other columns by name, is read as the link of the whole key with a warning; otherwise it goes through the table of that column's values.
  `FOR EACH offers.offer_id`, naming one column of the key, predicts once per distinct `offer_id`.
  A pair of columns whose values cannot match leaves the link out with a warning; a foreign key of several columns to columns other than the referenced table's primary key is left out with a warning.
- **One prediction per distinct value of a column.**
  `FOR EACH customers.city`, where `city` is neither the key of `customers` nor a link, now predicts once per distinct non-null value of the column, where 1.0 refused it.
  Each value's members are the rows holding it, and a target reached through them is aggregated per value: `PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city` adds up the transactions of each city's customers.
  The request's graph gains a table of the values, with a size feature counting only the members at or before the request's earliest anchor, and a link from each member to its value.
  A `WHERE` on another column of the table chooses which rows count toward each value; one on the value or on an aggregation chooses which values are predicted; a condition mixing both in one `OR` or `NOT` is read at the value's level, with a warning.
  Values are grouped by their exact bytes, `-0.0` and `0.0` as one; nulls belong to no value.
  A value is an entity from its first member's time on, and is read as the column holds it now.
  `VALUE_ENTITY` warnings say so, and name rows holding null, values that differ only by case or spaces, and values held by one row each; indices naming no value are refused, naming any value that differs only by case or spaces.
  The model is shown one hop more, so the members' neighborhood is as deep as for a prediction per row, within the limit of six.
  The built-in SQL sources build the table of values in one `GROUP BY` statement and draw from it in SQL, a member filter written as a masked column, so they read no whole table into memory; any other source's rows are read and grouped by the client, with the same values, labels and draw.
- **Keys a catalog declares only as constraints.**
  Databricks and Snowflake list a primary key as a constraint and flag no column, so a key of several columns read from them was lost and its links dropped.
  Inference now reads a table's primary key from one place, the catalog's primary-key constraint or else the columns it flags, whole and in its declared order.
  A column inside a link of several columns is never also given a link of its own guessed from its name, whether the schema is built or the key is set by an edit; a declared link stays.
  Relationships given to `from_source` name one column a side, so a link of several columns the source declares is kept beside them.
- **A column the schema left out is named as such.**
  A query naming a column the schema left out, such as a list, is refused saying the column holds a list and was left out, with what to do instead, rather than that it does not exist.
  `FOR EACH` on a list column is refused this way: put its elements in a table of their own, one row per element, linked to the table.
- **Messages name a table of values by its column.**
  Every validation message names a table of values as the column it holds the values of, never by its internal name.
  The notice of tables a request leaves out does the same, and walks the links of the graph the request is built over, so with a prediction per value a table linked to the members is said to be reached by no row, not to be unlinked.
- **A window read through a key of several columns, on SQLite.**
  SQLite compares a window's bound with the time column's stored text, so the core spells the bound as the column stores it.
  A read through a key of several columns rebuilt its keys and lost that spelling, so a row stamped exactly at the anchor and stored as `...T00:00:00Z` was left out.
  The rebuilt keys now keep everything said of each column.
- **A draw of values on Databricks.**
  The seeded draw of a table of values hashed `ROW_NUMBER()` at the width the database gives it; Databricks gives 32 bits and refused the hash's first overflow.
  The hash now widens its input to 64 bits on every database, which changes no draw.
- **A relationship to a column that is not a key.**
  A relationship pointing at a column that is not its table's primary key is now accepted, where 1.0 refused it, and goes through a table of the values the two columns hold: each row reaches every row of the other table holding its value, once.
  A value only one side holds still has a row of its own, so an aggregate over the other side gives it 0 rather than no label; a row holding null reaches none.
  A `VALUE_ENTITY` warning names the relationship.
- **One view of the schema's tables, keys and links inside the core.**
  The core now builds the schema a query is checked against itself, from the schema the client already sends, in one place for Python and Java.
  A primary key given as a one-column tuple, `primary_key=('id',)`, is now checked as the single key `'id'`, as Java and described schemas already were.
  `sdm_client.schema.query_schema`, an internal helper that looked public, is removed: the client sends the schema it holds, and the core builds the rest.
  A tabular request over a table keyed by several columns now resolves its query against the key read as one column, as the query was checked, where it used to take the key's first column.
- **The core makes every schema's checks and warnings.**
  Naming a key or a time column, and every edit of a schema's relationships, are checked by the core for every schema, including one pickled by an earlier client: such a schema now refuses a bad edit in the core's words, as a schema built today does.
  The advice `Schema.from_data` gives as it infers a schema of frames now comes from the core, in the same words and order: a text column holding dates, a key declined for its repeats, a table nothing can link to, and a key name several tables share.
  The Java client's `Schema.fromData` now gives the last three of these too, in its own words; it does not read text columns as dates, so it does not give the first.
  The advice on a query refused for an ambiguous link, naming the edit that keeps one of the links, now comes from the core too, in the same words.

### Fixed

- **A source reads a key set as often as it needs.**
  A key set (a `KeyIn` filter's keys, or a `neighbors` or `lookup` request's seeds) could be read only once: a second read failed in Java and read no keys in Python, so a source that read the keys again, such as one testing each row against them, failed or kept no rows.
  Each read of Python's `KeySet.reader` is now a new stream of every key, from the first, independent of any other. Java's `reader()` retains its existing reader identity so existing batch loops continue advancing; `openReader()` explicitly opens an independent replay. Close each acquired replay after use.
  A key set built from a reader reads it whole, once.
- **A source of your own no longer fails to describe once its tables add up past the fallback's row limit.**
  A `Source` answering only `describe` and `scan`, with `Fallback(max_rows=10_000_000)` as the documentation sets it, failed in `Schema.from_source` once all its tables together held more than 10M rows: the key counts read every table in one request, and the limit counted the rows of all of them.
  `max_rows` now holds each table scanned on its own; `max_bytes` still holds everything one request holds at once.
  `docs/reference/data-providers.md` says what each limit counts.
- **Reads of a table the client holds in memory are held to the source's limits.**
  A table the client holds for a link named as the entity, its link nulled where the member filter does not hold, was answered with no limit at all.
  It is now answered within the source's declared fallback limits, or, for a source declaring none, within the memory the process may still take.
- **The warning naming values that differ only by case lists them in one order.**
  For a prediction per value of a text column, the warning naming values such as `'Paris'` and `'paris'` listed each group in the order the source returned its rows, which a database reading on several threads can change from one run to the next.
  It now lists each group's values in their text's order, so the same data gives the same warning.
- **Snowflake takes a key set of more than about a million keys.**
  A read on Snowflake sent every key as one bound text, which fails past Snowflake's largest text, 16,777,216 bytes, at about a million keys (for example, every customer of the countries a prediction per country reaches).
  Such a key set now goes as several statements, each within that size, as it already did on Postgres and Databricks under their own limit.
- **A label read of more than 4,294,967,295 rows no longer starts again at the first row.**
  Where gathering labels copied or picked more rows than 32 bits count, the positions past that point wrapped round and named rows near the start, so the labels were wrong without a word.
  Positions past it are now taken as 64-bit positions, so every row is the one meant.
- **A Java source can answer decimal columns.**
  A `Source` written in Java whose answer held a decimal column failed the operation with `INTERNAL_ERROR`: Arrow Java places a decimal's 16-byte values at 8-byte boundaries, and the Java binding's reader of the answer stopped on them.
  The Java binding now reads a source's answer as the Python binding does, moving only misaligned values and checking every batch in full before using it.
  The generated coverage cases now also run in Java through a source of the caller's own that answers `describe` and `scan`, and give the same answers as over tables in memory.

- **The Trino example sources declare how Trino orders text.**
  The Python and Java Trino examples answer `lookup` and `sample_entities` themselves and did not declare `fallback_text_order`, so a table keyed by text or a UUID, or a time stored as text, was refused with `UNSUPPORTED_REQUEST`.
  They now declare `BINARY_UTF8`, the order Trino compares text in, and the guide to your own source says that any source answering a request that compares text must declare its order, and why.

- **A filter on a time column held as text.**
  `WHERE facts.at > 2024-02-01`, where `facts.at` is the time column and holds its dates as text (as SQLite holds every date), was refused: "facts.at has type string but constant 2024-02-01 has type time".
  The query check now reads a text column that means a time as a time, as every read of its values already does, so the filter is answered.
- **A source of your own holding its times as text.**
  A `Source` that stores its time column as text and declares how that text reads (`text_times`) was refused with `UNSUPPORTED_REQUEST` whenever the client worked out the earliest and latest time itself, which it does for a source that does not answer `time_bounds`.
  The client now reads those times by the reading the source declares, as it reads them everywhere else, so the request is answered.
- **A source of your own with text keys.**
  A `Source` that answers only `describe` and `scan`, as the reference's example does, was refused for a key of text, or a prediction per value of a text column, with a message calling it a defect: the client compared the text in memory and wanted the source to declare `fallback_text_order`.
  The client compares text by its bytes, and a source that compares no text itself has no other order to agree with, so the request is now answered.
  A source that answers a request comparing text itself, such as `lookup`, still declares `fallback_text_order` for the client to compare text for it; without it, the refusal is now `UNSUPPORTED_REQUEST`, saying what to declare.
- **An entity whose link to the aggregated table names no row has no label.**
  With `PREDICT SUM(facts.value, 0, 30, days) FOR EACH returns.returns_id`, where `returns.fid` links each return to a row of `facts`, a return whose `fid` names no row of `facts` was labelled 0, as if it had a row with nothing in the window.
  It now gets no label, as a return whose `fid` is null already did.
- **A prediction per value on Postgres.**
  `FOR EACH t.city`, and a key of several columns read one column at a time, failed on Postgres with a syntax error in the SQL the client wrote (`PROVIDER_ERROR`, sqlstate 42601).
  The lookup typed each value it looked up by the row type of the table it read, and the table of a column's values is a subquery, which has none.
  Each value is now typed by the column of the source table that holds the values, so the lookup is answered.
- **A repeated key is shown.**
  A key that repeats in a table in memory was refused saying it repeats `None`; the refusal now shows a value it repeats, when the schema is built and when a key is set, in Python and Java.
- **A warning is given once a call.**
  A ranking with `candidates=` asks one question per candidate, and each gave what it noticed, so a table no relationship connects was named once per candidate; each warning is now given once a call.
- **A target window that looks back says why it is refused.**
  `SUM(orders.amount, -30, 0, days)` reads rows already in the data, which the model is also given, so there is nothing to predict; the refusal now says so and what to write instead: a window starting at 0 or later to forecast, or the same window in `WHERE` to choose entities by recent activity.
- **A relationship of several columns a side is refused saying how to declare one.**
  `Relationship('lines', ['order_id', 'line'], 'orders', ['order_id', 'line'])` was refused as a message the core cannot read; every way a relationship arrives now refuses it saying that a `Relationship` names one column a side, and that a link of several columns is declared by one column of the key, read as the whole key where the table holds every column of it.
- **Indices naming no row are refused alike on every source.**
  On tables in memory they were refused as `Task references 2 unresolved row(s) ... after graph sanitization`; they are now refused naming the keys, in the same words as a database: `The primary keys [99, 98] do not exist in the 'c' table`.
- **A route through a table with no key, on a database or a source of your own.**
  `PREDICT SUM(sales.amount, 0, 30, days) FOR EACH promotions.promotion_id`, where `sale_promotions` links sales to promotions and has no primary key, failed with `INTERNAL_ERROR` on a database such as DuckDB or SQLite and on a `Source` of your own, though it was answered on tables in memory.
  Gathering labels asked every table a route steps through for its key, where a table the route steps down into, such as a bridge, is read by its links alone.
  It now asks for a key only of a table the route steps up into, so such a route is answered on every source, each sale counted once for each promotion it is linked to, however often the link repeats; two turns through a table with no key, such as `sales -> products <- stock -> shops`, are answered too.

- Dated intermediate rows now limit which targets a route reaches for each
  example. Future labels use each aggregation's own upper bound; history and
  lag inputs use the example's anchor (or an earlier history bound). Routes
  bound distinct keys and key associations by the existing source row and
  memory allowances, and split label reads before shared target rows produce
  oversized per-example indexes.
- `COUNT_DISTINCT` merges positive and negative floating-point zero, excludes
  NaN and null, and preserves the precision of distinct finite values.
- Grouped per-value sizes use bounded client reads when their member clock has
  a timezone or its catalog type cannot prove wall-time semantics, including
  bare `TIMESTAMP`. This preserves UTC cutoffs under non-UTC SQL sessions and
  sources that strip timezone metadata in transport; explicitly unzoned types
  retain grouped pushdown. Ambiguous types may therefore require more reads.
- **Snowflake samples ignored `random_seed`.**
  The draw now orders by a hash of the key and the seed (`ORDER BY HASH(<key>, <seed>) LIMIT <n>`) instead of `SAMPLE ROW`, which takes no seed, so the same seed gives the same rows on Snowflake as on the other sources, and the `SEED_IGNORED` warning is no longer raised for Snowflake sources.
  The not-null filters on the key/time column now apply before the draw, so a table with nulls in that column returns the requested number of rows instead of fewer.
  Matching the row-level draws of the other dialects holds for unique keys; with repeated keys, a key's rows are kept or dropped together.
- **Java Model Serving requests lacked the Databricks partner identifier.**
  The Java client now names itself `nvidia_structured-data-models-client/<version>` in the User-Agent, as the Python client does, so Databricks attributes its requests to the same partner product.
- **pandas 3.1.2 refused `Decimal` row labels.**
  A DataFrame whose index holds `Decimal` values raised `NativeBoundaryError` on pandas 3.1.2.
  The client now accepts 3.1.2, which changes none of the sorting code these labels rely on.

### Security

- **serde_json 1.0.157.**
  The Rust engine now uses serde_json 1.0.157, which fixes RUSTSEC-2026-0649, RUSTSEC-2026-0650 and RUSTSEC-2026-0659.

## 2.0.0 - 2026-11-25

2.0 moves the client's core logic into one shared Rust engine and adds Java support.
Python and Java now build the same requests, raise the same errors and return the same predictions.
This release has breaking changes, so read [Upgrading from 1.0.0](#upgrading-from-100) first.

### Highlights

- **One engine for Python and Java.**
  Validating queries, sampling data, building requests and reading results now happen in one Rust engine inside the client package.
  The separate relational-engine and PQL packages are retired.
- **Java support.**
  You can build the Java library from source; it has the same API as Python and uses the same engine.
- **Your own data sources.**
  One `Source` interface covers the built-in databases and any source you write yourself, in Python or Java.
- **Models without a NIM.**
  `SDMClient.in_process()` runs Kumo Tabular and Kumo Relational inside your Python process.
- **More and better context.**
  Filtered queries now get the full number of context examples they ask for, and every request tells you how its context was gathered.
- **Explanations.**
  `EXPLAIN PREDICT` shows which inputs drove each prediction, for both models.

### Upgrading from 1.0.0

1. **Uninstall the retired packages before upgrading.**

   ```bash
   pip uninstall structured-data-models-relational-engine structured-data-models-pql
   ```

   The old engine pins `structured-data-models-api==1.0.0`, which conflicts with 2.0.
   Write predictive queries with `sdm_client.PredictiveQuery` instead of `predictive_query`.
2. **Import the built-in sources from `sdm_client`.**

   ```python
   from sdm_client import DatabricksSource, DuckDBSource, PostgresSource, SnowflakeSource, SQLiteSource
   ```

   They take the same connections as before.
   Name the class you want: `Source(connection)`, which guessed it from the connection, is removed.
   A semantic model is now `source.semantic_model(name)`, which returns the same source class.
3. **Check your Python and platform.**
   2.0 contains compiled code, so it needs standard Python (CPython) 3.10 or newer on Linux (x86-64 or ARM64), macOS (Intel or Apple silicon) or Windows (x86-64).
   It no longer installs on PyPy, Alpine Linux, 32-bit systems or Windows on ARM.
4. **Update error handling.**
   - An empty table raises `StructuredDataError` (code `INVALID_REQUEST`) instead of `RuntimeError`.
   - A column of an unsupported type, such as a struct or a map, raises `UnsupportedRequestError` instead of `ValueError`.
   - A failing database query raises `StructuredDataError` with code `PROVIDER_ERROR` instead of `INTERNAL_ERROR`.
5. **Expect small differences in predictions.**
   2.0 sends more complete and more exact data than 1.0; see [Improved](#improved).
6. **Features of the old engine that are gone:** Snowflake SPCS serving, the engine's telemetry and progress logging, and the extras `snowflake-serving`, `explain` and `relbench`.
   `generate_summary` is replaced by `ExplanationSummarizer`.
   A schema can no longer be pickled.

### Added

- **Java support.**
  Build the JAR from source as described in [`java/README.md`](java/README.md).
  It has the same API as Python and runs on the same platforms.
  It is not yet published to a Maven repository.
- **Your own data source.**
  Write a class with two methods, `capabilities()` and `answer()`, to read data from any system, such as Trino.
  The client asks it for data and it answers with Arrow tables; it never has to handle SQL from the client.
  See [Your own source](docs/reference/data-providers.md).
- **Running models in process.**
  `SDMClient.in_process()` runs both models in your Python process, with the same calls as a NIM.
  Install it with the `in-process` extra.
- **Explanations.**
  `EXPLAIN PREDICT` returns gradient explanations for both models, including each forecast step.
  `result.explanations` also shows which context columns go with each outcome.
  `ExplanationSummarizer` writes a short summary of an explanation with an LLM.
- **Context report and time limit.**
  `Request.context_report` tells you how many examples were drawn, how many qualified and why drawing stopped.
  `context_time_limit` caps the time spent drawing context (five minutes by default).
- **Schema tools.**
  Infer metadata and links (`infer_metadata`, `infer_links`), review them (`metadata_report`, `link_report`), edit a schema (`with_relationship`, `without_table`, `with_sql_column` and more), and draw it (`to_mermaid`, `to_html`, `visualize`).
- **Questions without a predictive query.**
  `RelationalTask` and `Schema.materialize_examples` ask a question from labelled examples, and `build_timeseries` builds a forecast's input from a series.
  `PredictiveQuery.labels` computes a query's historical labels without calling a model.
- **RelBench datasets** load with `Schema.from_relbench`.
- **Hosted endpoints.**
  `exact_url=True, bearer_token=True` calls an endpoint at one exact URL with a bearer token, such as a model in the NVIDIA API catalog.
- **Snowflake quickstarts** for both models in `examples/snowflake/`.
- **Smaller additions:** `end_time_column` on tables, `InferenceConfig` for relational settings, and `Request.sanitization_report`, which lists rows left out of an in-memory request.

### Improved

- **Large populations in one call.**
  `materialize()` gathers any number of entities, and `predict()` splits them into calls of 10,000 rows and returns one result in order.
  If a call fails, the answers already received are kept on the error, so you only ask again for the rest.
- **No client-side limits.**
  The client no longer applies its own copies of the endpoint's limits, such as 10,000 context rows or a 30 MiB request, so a deployment that allows more is not held back.
  The defaults stay the same.
- **Faster cached Tabular predictions.**
  Predicting with a fitted Tabular session no longer re-encodes the cached context; a one-row prediction went from about 470 ms to 50 ms in our benchmark.
- **Context uploaded once.**
  A prediction split over several calls sends its shared context once, through a temporary session.
- **Fresh schema on every run.**
  Each `materialize()` re-reads the table definitions, so a column dropped or changed since you built the schema is noticed.
- **Newer libraries.** DuckDB 2 and pandas 3.1 are supported.
- **More reliable requests.** An HTTP 408 timeout is retried, like 429, 502, 503 and 504.
- **More complete and exact data,** which can change predictions slightly:
  - a related table sends its own primary key instead of a generated `__node_id`;
  - a foreign key reached by several paths is filled from all of them, not just the first;
  - integer keys stay exact even next to missing values (1.0 rounded keys past 2^53);
  - a column whose name contains a dot is sent instead of dropped.
- **Same results on every platform,** which can also change predictions slightly:
  - rows with equal timestamps, and sampled Tabular context, keep a stable order;
  - `SUM` and `AVG` labels are computed the same way whatever pandas version is installed.

### Fixed

- **Filtered queries got too few context examples.**
  The client sampled 10,000 entities for 1,000 examples and applied the `WHERE` afterwards, so a filter that keeps 1 entity in 60 left only about 170.
  The conditions now run in the database while sampling, so the model gets all 1,000 examples, which should improve predictions, and the database sends only the rows that qualify.
  This includes windowed conditions such as `COUNT(orders.*, -30, 0, days) > 1`.
- **Text columns made Kumo Relational refuse the request.**
  A `text` column is now left out of the request with a warning, since the model does not read text.
- **Queries longer than 1,024 characters** were refused by the NIM; they are now answered.
- **Databricks timestamps** depended on the client machine's time zone; they are now read in UTC.
- **Databricks decimals** lost precision (`997.6700000000001` instead of `997.67`); they are now sent exactly.
- **Large PostgreSQL `NUMERIC` keys** above `2**63 - 1` raised `OverflowError`; they are now kept exactly.
- **pandas 3.1:** a relational prediction over tables without a time column failed; it now works.
- **DuckDB 2:** `read_table` made an extra copy and printed a warning; it no longer does.
- **Link predictions without candidates** were sent and then refused by the endpoint; the client now refuses them right away with a clear error.
  Use `RANK TOP k` with `candidates=` instead.

### Removed

- The `structured-data-models-pql` and `structured-data-models-relational-engine` packages.
- `sdm_connectors.Source`, `DatabricksSource`, `SnowflakeSource`, `PostgresSource`, `DuckDBSource`, `SQLiteSource` and `SemanticModel`; use the classes in `sdm_client`.
- `Source(connection)` and `Source.backend`.
- The old engine's Snowflake SPCS serving, telemetry, progress logging, and the `snowflake-serving`, `explain` and `relbench` extras.
- The `[relational]` extra now installs nothing; it is kept so existing install commands still work.

## 1.0.0 - 2026-10-15

First public release. The five distributions are versioned and published
together, and a given version of one is tested only against the same version
of the others.

### Added

- A typed client for the `kumo-tabular` and `kumo-relational` models: one-shot
  predictions, fitted sessions that reuse a pinned context, predictive queries,
  and results as pandas frames.
- `Schema.from_data` for tables already in memory, and `Schema.from_source` for
  sampling tables where they live, without loading a warehouse into pandas.
- Connectors for SQLite, DuckDB, PostgreSQL, Lakebase, Snowflake, Databricks,
  local CSV and Parquet, and S3.
- Conversion of a Databricks metric view and a Snowflake semantic view into a
  schema, including the metric view's filter, and guarded evaluation of the
  expressions a view's author wrote.
- `SDMClient.for_databricks_serving(endpoint)` for a model served on Databricks,
  with `warehouse()` and `lakebase()` for the SQL warehouse and Lakebase.
- A Databricks get-started notebook,
  `examples/databricks/kumo_relational_quickstart.ipynb`, which deploys the
  model to a serving endpoint, loads the AdventureWorks sample tables into
  your schema, and checks each prediction against what actually happened.
- A Databricks metric view name may hold a part SQL reads only quoted, such as
  the catalog in `my-catalog.sales.metrics`, without backticks.
- Wheels for the relational engine on CPython 3.10 to 3.13, manylinux_2_28,
  x86-64 and aarch64.
- A stated compatibility and deprecation contract, in
  [`docs/reference/stability.md`](docs/reference/stability.md).
- Publishing to PyPI through NVIDIA's Kitmaker service, which owns the PyPI
  project, and a CycloneDX SBOM attached to each GitHub Release.
- A relational `materialize()` gathers more entities than one call scores as
  several calls: batches of 10,000, or 200 for a temporal link prediction, sent
  one call each and returned as one result. Each call's rows are numbered from
  where the last call's ended, so `to_pandas()`, which orders by that number,
  gives the indices back in the order they were asked for rather than
  interleaving the batches. `materialize(rows_per_call=)` asks in smaller
  batches than the endpoint's cap, which is what a graph wide enough to outrun
  the 30 MiB body needs, and what a deployment holding to less than 10,000
  needs. It only goes down: a larger call buys a refusal rather than a bigger
  call.
- A call that fails part way through carries the answers already paid for on
  the error, as `details['answered']` and `details['rows_answered']`, rather
  than discarding them. A forecast keeps its answered steps the same way, with
  how many under `details['parts_answered']`. A ranking keeps only that count,
  because an order over some of its candidates is a different answer rather
  than part of the one that was asked for.
- In the relational engine, `batch_mode(batch_size='max')` means 10,000
  entities a batch, following the size the endpoint answers.

### Distributions

| Distribution | Import |
| --- | --- |
| `structured-data-models-client` | `sdm_client` |
| `structured-data-models-api` | `sdm_api` |
| `structured-data-models-pql` | `predictive_query` |
| `structured-data-models-connectors` | `sdm_connectors` |
| `structured-data-models-relational-engine` | `sdm_relational_engine` |

They pin each other by exact version and are upgraded together.
`predictive_query` is an internal dependency: write predictive queries through
`sdm_client.PredictiveQuery`.

### Behaviour worth knowing before you rely on it

**`materialize()` picks the model from the schema's shape unless you name
one.** A schema sampled in place, or holding more than one table, or holding a
relationship, is gathered relationally; anything else is tabular. Pass
`model=` when that is not what you want.

**`id` holds the key you asked about, on both models.**

**A time column is inferred by rule, not by name alone.** A timestamp empty in
more than half the rows is not taken, nor one holding a single value wherever
it holds any unless the table has one row, nor one named for when a row was
loaded or synced, nor a date of birth. A last-edit stamp such as
`ModifiedDate` is not taken on a table another table links to, and on a table
nothing links to only when it is the one timestamp left. Of several left, a
`created` stamp wins, otherwise the one whose values start earliest, with
placeholder dates such as 1900-01-01 and 1970-01-01 ignored. These read the
whole table, and a column they could not read stays a candidate. Pass
`time_columns=` to decide it yourself.

**A `DECIMAL` column travels as the number its type allows.** A decimal
declared with no scale, holding whole numbers that fit, is sent as `int64`;
one too wide for `int64` is sent as its digits in a string, which keeps every
one of them; anything else, including a decimal whose declared scale is above
zero, is sent as `float64`. A value a `float64` JSON reader would not read
back exactly is refused rather than quietly rounded. Send the column as
strings to keep a fractional decimal exactly.

**A CSV or Parquet column with blanks keeps its type instead of becoming
`float64`.** That is what stops an identifier past 2**53 being rounded before
the wire rules could catch it.

**`Schema.from_source` counts each key's repeats and missing values by
default.** A schema that would once have been built quietly may now warn or
raise. Pass `check_keys=False` to skip it.

**A semantic model's expressions may call only pure, deterministic built-in
functions, from an allowlist per dialect.** Pass `trust_expressions=True` to
keep a column that calls anything else.

**A batched `materialize()` is bounded, and a question asked in parts is not
batched.** Every batch is built, with its own context, before the first is
sent, so more than 100,000 entities, or more than 100 calls, in one
`materialize()` is refused rather than held in memory at once. A ranking or a
forecast is asked in parts, each part is already a call, and the fan-out budget
counts those. Where the context is itself over the 30 MiB body no batch is
small enough, and the refusal says which options do come down instead.

**`predictive_query` is not public API.** Write predictive queries through
`sdm_client.PredictiveQuery`.

**A public name hands out a public type**, bar a few exceptions recorded with
their reasons in `tests/test_release_contract.py`, which can only shrink.

### Compatibility

- The four pure-Python distributions support Python 3.10 to 3.14.
- The `snowflake` extra holds `snowflake-connector-python` below 5. The 5.0
  driver changed the shape of its connection surface, and this release is
  tested against 4.
- The relational engine ships Linux wheels only, for CPython 3.10 to 3.13 on
  manylinux_2_28 x86-64 and aarch64. There is no source distribution, so
  `structured-data-models-client[relational]` does not install on macOS,
  Windows, musl, or an older glibc.
- What a version bump means is in
  [`docs/reference/stability.md`](docs/reference/stability.md); how a request
  is built and sent is in [the architecture
  notes](docs/about/architecture.md).
