# Your own source

A `Source` is where a schema's data is read.
The built-in sources (`DuckDBSource`, `SQLiteSource`, `PostgresSource`, `DatabricksSource`, `SnowflakeSource`, and in Java `DatabricksSparkSource`) read a database through your connection, with SQL the library writes.
They are sources like any other: the client reaches every source through the same `capabilities()` and `answer()`, and a built-in source asked directly answers exactly what an operation over it receives.
To read data through your own code instead, subclass `Source` in Python or implement it in Java.
Do that for an engine the client has no built-in source for, or to control exactly how each read runs.
Python and Java take the same source, with the same requests, in each language's own types.

The client never sends your source SQL.
It sends typed requests, such as "these columns of this table", and the source answers each with Arrow data.

## A complete example

This source serves two in-memory tables.
It answers the two requests every source answers, `describe` and `scan`, and lets the client answer every other request in memory from scans.

```python
import datetime

import pyarrow as pa
import pyarrow.compute as pc

from sdm_client import PredictiveQuery, Relationship, Schema, Source
from sdm_client.provider import (
    Capabilities,
    Describe,
    DescribePart,
    Fallback,
    KeyIn,
    NotNull,
    Scan,
    TimeRange,
)

START = datetime.datetime(2024, 1, 1)
TABLES = {
    'users': pa.table({'id': [1, 2, 3], 'age': [25, 40, 35]}),
    'orders': pa.table(
        {
            'order_id': list(range(60)),
            'user_id': [i % 3 + 1 for i in range(60)],
            'amount': [float(i) for i in range(60)],
            'placed': [START + datetime.timedelta(days=6 * i) for i in range(60)],
        }
    ),
}


class InMemorySource(Source):
    def capabilities(self):
        # The client answers every request not declared here in memory, from
        # scans, within these limits.
        return Capabilities(fallback=Fallback(max_rows=10_000_000, max_bytes=2**31))

    def answer(self, request, expected):
        if isinstance(request, Describe):
            return describe(request, expected)
        if isinstance(request, Scan):
            table = TABLES[request.table.table]
            for condition in request.filters:
                table = table.filter(holds(table, condition))
            table = table.select(list(request.columns))
            return table if request.limit is None else table.slice(0, request.limit)
        raise NotImplementedError(request.name)


def describe(request, expected):
    names = [relation.table for relation in request.tables] or list(TABLES)
    if request.part is DescribePart.TABLES:
        rows = [{'table': name} for name in names]
    elif request.part is DescribePart.COLUMNS:
        rows = [
            {'name': f.name, 'type': str(f.type), 'not_null': False, 'primary_key': False}
            for f in TABLES[names[0]].schema
        ]
    else:
        rows = []  # No keys, foreign keys or namespace: the schema names them.
    return pa.Table.from_pylist(rows, schema=expected)


def holds(table, condition):
    column = table[condition.columns[0] if isinstance(condition, KeyIn) else condition.column]
    if isinstance(condition, NotNull):
        return pc.is_valid(column)
    if isinstance(condition, KeyIn):
        keys = condition.keys.reader.read_all().column(0)
        return pc.is_in(column, value_set=keys.cast(column.type))
    if isinstance(condition, TimeRange):
        mask = pc.is_valid(column)
        for bound, inclusive_op, exclusive_op in (
            (condition.lower, pc.greater_equal, pc.greater),
            (condition.upper, pc.less_equal, pc.less),
        ):
            if bound is not None:
                op = inclusive_op if bound.inclusive else exclusive_op
                mask = pc.and_(mask, op(column, pa.scalar(bound.value.value, column.type)))
        return mask
    raise NotImplementedError(type(condition).__name__)


schema = Schema.from_source(
    InMemorySource(),
    primary_keys={'users': 'id', 'orders': 'order_id'},
    time_columns={'orders': 'placed'},
    relationships=[Relationship('orders', 'user_id', 'users', 'id')],
)
request = PredictiveQuery(
    'PREDICT SUM(orders.amount, 0, 30, days) FOR EACH users.id WHERE users.age > 30',
    schema,
).materialize(indices=[2, 3])
print(request.context_report)
```

The same source in Java implements `com.nvidia.sdm.Source`, whose `answer` returns an `ArrowReader`.
The complete, runnable version is [`InMemoryProviderExampleTest.java`](../../java/src/test/java/com/nvidia/sdm/InMemoryProviderExampleTest.java); its core is:

```java
class InMemorySource implements Source {
  public Capabilities capabilities() {
    return Capabilities.builder().fallback(10_000_000, 1L << 31).build();
  }

  public ArrowReader answer(
      DataRequest request, Optional<Schema> expected, BufferAllocator allocator) throws Exception {
    if (request instanceof DataRequest.Describe describe)
      return describe(describe, expected.orElseThrow(), allocator);
    if (request instanceof DataRequest.Scan scan) return scan(scan, allocator);
    throw new UnsupportedOperationException(request.name());
  }
}

Source source = new InMemorySource();
var schema =
    Schema.fromSource(
            source,
            FromSourceOptions.builder()
                .table("users")
                .table("orders")
                .primaryKey("users", "id")
                .primaryKey("orders", "order_id")
                .timeColumn("orders", "placed")
                .build())
        .withRelationships(List.of(new Relationship("orders", "user_id", "users", "id")));
```

## Keep sensitive data out of predictions

When you build a schema, the SDK checks column names, sensitivity labels and
your permissions before requesting row previews or samples. It skips an
entire table if a column looks like a secret, even if you approved the
column. If only the name triggered the check, explicitly exclude that
column to keep the other fields. A secret label always removes the table.
A personal identifier such as an email address stays out unless
you approve how to use it. Warnings name the table or column without
showing values.

Suppose a customer table contains email addresses and the login table
stores an API token under the name `Blob`. To match spending predictions
by customer ID, leave email out and mark the token explicitly.

```python
permissions = {
    'Logins': {'Blob': 'secret'},
    'Customers': {
        'CustomerKey': {'key': 'Match spending predictions to customers'},
        'Email': 'exclude',
    },
}
schema = Schema.from_source(
    source,
    primary_keys={'Customers': 'CustomerKey'},
    column_permissions=permissions,
)
```

Use `Schema.from_data(tables, column_permissions=permissions)` for pandas.
Java accepts `ColumnPermissions` in `Schema.fromData` or through
`FromSourceOptions.builder().columnPermissions(permissions)`.

```java
var permissions = new ColumnPermissions()
    .secret("Logins", "Blob")
    .allowKey("Customers", "CustomerKey", "Match spending predictions to customers")
    .exclude("Customers", "Email");
```

- Permission names use the schema's table aliases and exact column names.
  A matching key can appear in model input to identify rows and join tables.
  It cannot become a feature through a schema edit. Declare the primary key
  or relationship for matching. An excluded required key needs review.
- Use `{'feature': 'Predict contact preference'}` or Java `allowFeature` only
  if that use is approved. Give each approval a nonempty purpose. The SDK
  enforces the role. Your application must enforce the business purpose.
  The purpose text stays out of model requests.
- A custom Source can return `{'Logins': {'Blob': 'secret'}}` from
  `column_sensitivity()` or the equivalent map from Java `columnSensitivity()`.
  Use the exact physical table name, including case and any schema or catalog
  in the source reference. Label each field `secret` or `personal`. For pandas,
  set `frame.attrs['sdm_sensitivity'] = {'Blob': 'secret'}`. For Java Arrow,
  set the field metadata entry `sdm_sensitivity` to the label.
- Names such as `ApiToken` and `Email` are hints. The SDK cannot find every
  secret. Built-in SQL Sources do not import warehouse classifications.
  Restrict access at the source and declare sensitive fields explicitly.
  Rebuild schemas when permissions or labels change, including saved schemas
  created before these checks.
- Direct tabular requests reject unapproved inputs. Remove those fields
  before submitting the request. For calculated SQL columns on tables with
  exclusions or matching-only grants, use a database view that exposes
  only approved inputs. Use restricted base tables for semantic models,
  which do not accept column permissions.

## A source over a query engine

The Trino example is a complete source over a query engine the client has no built-in source for, in both languages: [`trino_source.py`](../../packages/structured-data-models-client/tests/trino_source.py), over Trino's HTTP protocol with the standard library, and [`TrinoSource.java`](../../java/src/test/java/com/nvidia/sdm/examples/TrinoSource.java), over Trino's JDBC driver.
Each uses only the public API, and turns every request it declares into one Trino query:

- `describe` reads the tables, columns and namespace from Trino's `information_schema`; Trino declares no keys, so the schema names them.
- `scan` and `preview` are a `SELECT` with the request's filters, every filter kind written in Trino's SQL.
- `count_rows` is a `count(*)`, which writes every filter, since a count is exact.
- `sample_entities` orders the rows by a hash of each key and the seed, so the same seed draws the same rows.
- `lookup` joins the seeds' key set to the table, with a key limit, so a large key set reaches it as several lookups.
- `neighbors` joins the seeds' key set to the table within each seed's window, and keeps the first rows of each seed with `row_number()` where the request limits them.
- `time_bounds` and `column_ranges` are `min`, `max` and `count`, one query each.
- Where a request reads a column as a time (`time_bounds`, and `neighbors` with a window or a time order), the source first reads the column's type from `information_schema`, which says how to read it: a timestamp with a zone at its UTC instant, any other at its wall clock.
- `fallback_text_order` is `BINARY_UTF8`, since Trino compares text by its bytes, as the fallback does; without it, a text or UUID key was refused.
- `failure` reads Trino's error codes into the `FailureFacts` they mean, such as a table that does not exist.

The two requests left, `key_counts` and `repeated_key`, are answered by the client from scans within the declared fallback.
Each value is written as a literal of its `Value.type`, so a decimal keeps its precision and a timestamp its unit.
[`test_trino_source.py`](../../packages/structured-data-models-client/tests/test_trino_source.py) and [`TrinoProviderTest.java`](../../java/src/test/java/com/nvidia/sdm/TrinoProviderTest.java) run them against a Trino server named by `SDM_TRINO_TEST_URL`: they build a schema, materialize queries keeping exactly the examples the data holds, split a key set past the key limit, and fail an operation over a dropped table with `PROVIDER_ERROR`.

## What a source must answer

| Request | Who answers it |
|---|---|
| `describe` | Always the source |
| `scan` | Always the source |
| `preview`, `count_rows`, `key_counts`, `time_bounds`, `column_ranges`, `repeated_key`, `sample_entities`, `neighbors`, `lookup` | The source, where it declares the request in `Capabilities.optional`; otherwise the client, in memory, from scans, within `Capabilities.fallback` |

Without a fallback, every request the source does not declare fails with `UNSUPPORTED_REQUEST`, so a source answering only `describe` and `scan` declares one.
`max_rows` holds each scan on its own: a request reading several tables, such as `key_counts` over every table of a schema, may read each table up to it.
`max_bytes` bounds the memory retained by a request: its seeds, current scan page, working state, and answer. Counts, ranges, key checks, lookups, and neighbor selection consume pages without retaining discarded rows. Exact key checks retain encoded distinct keys across pages and can still exceed this limit. Schema range and key checks share a scan where both use the fallback, and reuse a duplicate example instead of scanning again.
If either limit is exceeded, the request fails with `UNSUPPORTED_REQUEST` and rule `fallback_limit`. A schema check that reaches a limit cannot substitute a preview for the full column. A new request reads the current data.

### Schema discovery

The client keeps declared types and reuses counts it already has. It previews up to 1,000 rows. When a column's meaning depends on its values, a large table can need one additional sample of up to 1,000 rows shared across columns. The warning includes the row count and seed. The default seed is 42, capped at the source's maximum. Samples can differ across engines and can miss rare values.

The built-in SQL sources order rows by a seeded hash using the key or, for keyless tables, the retained columns. SQLite hashes positions in key order. A custom source can provide seeded, stable `sample_entities` for keyed tables. Otherwise a bounded scan can collect a sample, check for missing values and share work with key and time checks. A keyed scan reuses measures identified by name and numeric columns with 1,000 distinct values in the preview. For other numeric columns, the scan stops counting distinct values at 1,000. Reaching that threshold anywhere in the table confirms a numerical column even when the sample contains mostly repeats. If neither method is available, the client warns when it has to rely on the preview.

A blank sample alone cannot prove a column is empty. The client checks whole-table counts when available and warns if it cannot confirm. An empty column stays in the schema. In Python, `column.untyped` marks a column with neither a type declaration nor a type from the source. Its string placeholder carries nulls. Describe the table again when values appear. A later read that would lose numeric precision when converted to the saved type fails with the column name.

An optional sample that exceeds a source limit falls back to the preview
with a warning. A required key count or time range must finish within the
source limits. Hashing a row for sampling does not require a text ordering.

### Checking filter values

For `=` and `IN` filters on text or categorical columns, the client checks each
literal against the visible rows, across all dates. It leaves exclusions,
patterns and target comparisons unchanged. The source can return extra
rows, so the client checks exact matches locally.

If the source supports comparisons or membership tests, the client asks for
matching rows first. A source without those filters may have to scan the
column. When a key repeats, the client must keep the first row before
testing its value. If a source limit prevents verification, the request
stops instead of guessing whether a value exists. Spelling suggestions
are optional. A separate lookup for suggestions reads at most 4,096 rows.

### Prediction sampling

Declare `sample_entities` to draw samples in the source. Otherwise the client counts eligible rows and shuffles their positions in sorted order using the requested seed. When space permits, it records the first 16 bytes of each encoded sort key during that scan. A second scan finds the selected rows even if the source returns batches in a different order. Shared prefixes or a tight memory budget can require more scans to resolve the exact order. Each scan obeys `max_rows`. The index, selected rows and working memory count toward `max_bytes`.

Text clock batches may need a second read of the same selection to resolve date order without buffering the column.

A source that declares any request comparing text must also declare its text order, `fallback_text_order` (Java `fallbackTextOrder`).
Every optional request but `preview`, `count_rows` and `time_bounds` can compare text: a text key, a UUID key, a key of a column's values, or a time stored as text.
Within one operation some of these requests reach the source and others the fallback, which compares text by its UTF-8 bytes, and the two must agree on which text comes first, or one request would read rows another skips.
So a source that answers such a request and declares no text order is refused with `UNSUPPORTED_REQUEST` as soon as the fallback would compare text for it.
Declare `BINARY_UTF8` where the engine compares text by its bytes, as Trino does with no collation; an engine comparing by a locale's collation answers every such request itself, and so declares every one of them, or none.

`expected` is the exact schema the answer must have, for the requests whose answer the client shapes: `describe` and `key_counts`.
For the others it is empty, and the answer holds the columns the request names, in order, typed as the source stores them.
Every source answers in these shapes, the built-in sources included.

A `time_bounds` answer has one row per column asked, in order: `table_index`, the column's position in the request (an `int32` or `int64`), then `min_date` and `max_date`, its smallest and largest value, null where no row holds one.
Each bound is of the column's own type: a timestamp of any unit or zone, a date, or text, as a source with no time type stores it.
The client reads a timestamp with a zone at its UTC instant, a date at its midnight, and text by the reading `Capabilities.text_times` declares.

The client reads `capabilities()` once at the start of each operation, before any request of it, so a source may keep what it learns within one operation, as the built-in sources keep the namespace they settle.

A `scan` or `preview` with a `limit` asks for at most that many rows, any of them.

### The `neighbors` answer

A `neighbors` request asks, for each seed, for the rows of `table` that hold the seed's key.
The seeds come as a key set (`seeds`): the key's columns (`key`, or `key_1`, `key_2`, ... for a key of several columns), `batch`, each seed's position, and any time columns the window reads.
The answer has one row for each pair of a seed and a row of the table holding its key, every part of the key present and equal.
Its first column is `__kumo_batch__` (`BATCH_COLUMN`), the seed's `batch` value, of the key set's `batch` type and never null.
The columns the request names follow, in order, each of the column's own type.
A seed whose key no row holds gives no row, and a key held by several seeds gives its rows once for each of them.

`window`, where given, keeps a row for a seed only if the row's `window.column`, read as a time, lies within the seed's bounds.
Each bound is a seed column, a `timestamp[ns]` without a zone, inclusive or not as the bound says.
The row's time is read as the client reads it: a timestamp at its wall clock, a timestamp with a zone at its UTC instant, a date at its midnight.
A row whose time is null, or a seed whose bound is null, keeps nothing.

`per_seed`, where given, keeps at most that many rows for each `batch` value, the first in `order`, and the answer is then sorted by `batch` and that order.
`order` is a list of terms, each a column, ascending or descending, with nulls first or last; a term with `as_timestamp` orders by the column read as a time, as the window reads it.
The client builds the terms so that they order the rows completely.
`per_seed` is a count (`Count`), a negative number (`AllBut`), which keeps no row, or an expression in the source's own SQL (`SqlLimit`), which a source over SQL may write as the bound on each row's rank.
Without `per_seed` there is no `order`, and the rows may come in any order.
In SQL, the answer is the seeds joined to the table on the key and the window, with `row_number() OVER (PARTITION BY batch ORDER BY ...)` kept to the limit where one is given, as [`trino_source.py`](../../packages/structured-data-models-client/tests/trino_source.py) writes it.

A `column_ranges` answer is one row: `count`, the table's rows, then for each column asked, in order, `min` and `max`, its smallest and largest value of the column's own type (null where no row holds one), and `count`, the rows holding a value.

## Making a source fast

A source that answers only `describe` and `scan` is complete: the client answers every other request in memory, from scans.
Each of those scans reads every row of the table the request names, so on a large table the reads, not the model, take most of the time.
Declaring an optional request in `Capabilities.optional` and answering it moves that work to the engine, which reads only what the answer needs:

| Request | What declaring it saves |
|---|---|
| `neighbors` | The rows related to each seed are read by a join, where the fallback reads the whole table for each request. It is asked for every table a query aggregates, once per hop, so it matters most. |
| `lookup` | The row of each seed's key is read by a join, where the fallback reads the whole table. |
| `sample_entities` | The sample is drawn by the engine, where the fallback reads the whole table to draw it. |
| `time_bounds` | One `min` and `max` per time column, where the fallback reads the whole column. |
| `column_ranges` | One `min`, `max` and `count` per column, where the fallback reads the whole columns. |
| `count_rows`, `preview` | A count, or a few rows, where the fallback reads the whole table. |

Measured on one machine, over tables of 10 million rows, the Trino example declaring `neighbors`, `time_bounds` and `column_ranges` took a query aggregating over several hops from 76 s to 37 s, and a query whose entities are the values of a column from 128 s to 40 s.
The built-in DuckDB source took 25 s to 51 s on the same queries.
A source that declares a request must answer it exactly as the client would: the same rows, and, with `per_seed`, the same order.
Running the same queries with and without the request declared, and comparing the requests they make, checks that, as [`test_trino_source.py`](../../packages/structured-data-models-client/tests/test_trino_source.py) does.

## Optional operations without SQL

Custom sources can opt into the same typed optimizations used by built-in sources.
Each capability defaults to false, on its own; an operation not declared keeps its bounded fallback.
Python uses the types in `sdm_client.provider`; Java uses the matching nested records in `DataRequest` and builder methods on `Capabilities`.

- Tables of groups (`grouped_relations`, `grouped_parts`, `group_memberships`, `group_member_reads`) have [their own section](#tables-of-groups).
- `Relation.derived_time` is a `DerivedTimeColumn`: follow its `DerivedTimeStep` links, read its named column, and append a time using `TimeReading.TIME` or `YYYYMMDD`. Missing links and invalid YYYYMMDD dates produce nulls.
- `PathTotals` carries a `PathRead` and `PathTotal`. Follow distinct keys through every `PathHop`, preserve duplicate fact rows, and apply each seed's exact lower and upper time bounds. Return the int64 columns `BATCH_COLUMN`, `PATH_GROUP`, `PATH_COUNT`, `PATH_HIGH`, `PATH_LOW`, and `PATH_VALUE`. A broken climb has a null group; the exact sum is `high * 2**32 + low`; MIN/MAX use `PATH_VALUE`.

These forms contain no SQL expressions. They are separate from `derived_relations`, which supports a source's SQL expressions for semantic models.
Advertise an optimization only when the source implements its whole contract. A source that cannot apply a join or a date window exactly must leave that capability disabled. The core sends path totals only for eligible unfiltered exact aggregates; other aggregates use row reads. If the declared fallback budget is insufficient, the operation fails with a resource-limit error. If a declared source operation fails, that failure is reported rather than silently retried as a scan.

## Tables of groups

A query can predict once per value of a column, as `FOR EACH orders.channel` does.
The client then needs a table of groups: one row per value.
By default it scans the source's rows and builds that table itself.
A source can build it instead, so the client reads one row per group, not every row.
Three capabilities ask for that, one for each kind of group.
A fourth lets a source answer every read of a group across tables.

The examples below continue the complete example above.
They give each user a segment and a city, and each order a channel:

```python
TABLES['users'] = pa.table(
    {'id': [1, 2, 3], 'age': [25, 40, 35], 'segment': ['a', 'b', 'a'], 'city': ['Paris', 'Paris', None]}
)
TABLES['orders'] = TABLES['orders'].append_column(
    'channel', pa.array(['web', 'app', 'web', None] * 15)
)
```

Every fourth order (3, 7, 11, ...) has no channel.
The examples read labels at 2024-03-01, whose 30-day window holds orders 11 to 15.

### A group on one column

A source declaring `grouped_relations` is asked for the table as a `scan` whose `table.group` is a `Grouped`.
For `FOR EACH orders.channel` the request is:

```text
Scan(
    table=Relation(
        parts=('__kumo_values_...',),
        group=Grouped(
            columns=('channel', '__kumo_rows', '__kumo_first'),
            sides=(GroupedSide(table=Relation(('orders',)), columns=('channel', 'placed'), members=True),),
            binary_order=True,
        ),
    ),
    columns=('channel', '__kumo_rows', '__kumo_first'),
)
```

- `Relation.parts` is a name the client makes up; no table of the source has it.
- `GroupedSide.table` is the table holding the values. `members` says its rows are the ones to count.
- `GroupedSide.columns` names the value's column, then that table's time column where it has one.
- `Grouped.columns` names the answer's columns, in order.
- `binary_order` marks text values, ordered by their UTF-8 bytes. `floats` marks float values, with `-0.0` read as `0.0`.

The answer has one row per distinct value:

| Column | Type | Holds |
|---|---|---|
| The value's column, here `channel` | The column's own | The value |
| `__kumo_rows` | `int64` | How many member rows hold the value |
| `__kumo_first` | The time column's own | The earliest member time; asked only where the members have a time column |

Leave out the rows whose value is null: they are in no group.
Then answer the scan as any other: apply its filters, keep its columns in order, and stop at its limit.
The rows may come in any order.

To look up the groups a request names, the client reads the same relation again with a scan naming only the key, with a limit, and with a `KeyIn` filter where the source declares `In`.
Answer it the same way.
A source that declares `lookup` is also asked it over this relation.

The client counts the rows that hold no value, for the warning `VALUE_ENTITY`.
A source declaring the `IsNull` filter is asked a `count_rows` with an `IsNull` filter.
For a group of several columns that filter is an `AnyOf` of `IsNull` filters, sent only where the source declares `AnyOf` too.
Otherwise the client reads the columns within the source's fallback limits, and counts nothing past them.
Without fallback limits it counts nothing, and no warning names such rows.

The client reads the two numbers but does not show them to the model.
`__kumo_first` decides when a group can be a past example: only from its first member time on.
`__kumo_rows` gives the warning `VALUE_ENTITY` when most values are held by one row each.
The model's table of groups holds the key and its typed copy, `__kumo_group_<column>`.

This source builds the table with pyarrow:

```python
import dataclasses

import pandas as pd

from sdm_client.provider import Grouped, GroupedSide, Relation


def groups(group):
    """Each value, or combination of values, once: its member count and first member time."""
    (side,) = group.sides  # One side, whose rows are the members.
    width = len(group.parts) or 1  # Several columns have one entry in `parts` each.
    values, time = list(side.columns[:width]), list(side.columns[width:])
    rows = TABLES[side.table.table]
    for column in values:
        rows = rows.filter(pc.is_valid(rows[column]))  # A row missing a value is in no group.
    totals = [(values[0], 'count')] + [(column, 'min') for column in time]
    counted = rows.group_by(values).aggregate(totals)
    names = values + [f'{column}_{how}' for column, how in totals]
    return counted.select(names).rename_columns(list(group.columns))


def scanned(table, request):
    """A scan's answer from a table already built: its filters, columns and limit."""
    for condition in request.filters:
        table = table.filter(holds(table, condition))
    table = table.select(list(request.columns))
    return table if request.limit is None else table.slice(0, request.limit)


class GroupingSource(InMemorySource):
    def capabilities(self):
        return dataclasses.replace(super().capabilities(), grouped_relations=True)

    def answer(self, request, expected):
        if isinstance(request, Scan) and request.table.group is not None:
            return scanned(groups(request.table.group), request)
        return super().answer(request, expected)


def labels(query, source):
    """Each group's label at 2024-03-01."""
    schema = Schema.from_source(
        source,
        primary_keys={'users': 'id', 'orders': 'order_id'},
        time_columns={'orders': 'placed'},
        relationships=[Relationship('orders', 'user_id', 'users', 'id')],
    )
    found = PredictiveQuery(query, schema).labels(10, anchor_time=pd.Timestamp('2024-03-01'))
    return dict(sorted(zip(found.ENTITY, found.TARGET)))


asked = Grouped(
    columns=('channel', '__kumo_rows', '__kumo_first'),
    sides=(GroupedSide(Relation(('orders',)), ('channel', 'placed'), members=True),),
    binary_order=True,
)
print(groups(asked).to_pandas().to_string(index=False))
print(labels('PREDICT SUM(orders.amount, 0, 30, days) FOR EACH orders.channel', GroupingSource()))
```

It prints the table of groups, then each channel's label:

```text
channel  __kumo_rows __kumo_first
    web           30   2024-01-01
    app           15   2024-01-07
{'app': 13.0, 'web': 26.0}
```

Orders 12 and 14 are web orders (12 + 14 = 26), and order 13 is an app order.
Orders 11 and 15 have no channel.
A source that does not declare `grouped_relations` is never asked for the table: the client scans `orders` and builds it, with the same labels.

### Groups of several columns

`FOR EACH users.(segment, city)` groups the users by two columns.
A source is asked for such a table only where it declares `grouped_parts` as well as `grouped_relations`.
The request differs from the one-column request in three ways:

- `Grouped.parts` holds one `GroupedPart` per column, in the key's order. Each carries its own `binary_order` and `floats`, and the `Grouped`'s own are false. A one-column request has no `parts`.
- `Grouped.columns` starts with the key's columns: here `('segment', 'city', '__kumo_rows')`. The users have no time column, so there is no `__kumo_first`.
- `GroupedSide.columns` starts with the key's columns too: here `('segment', 'city')`.

The answer has one row per combination some row holds.
A row with a null part is in no group.

`groups` above reads the key's width from `parts`, so this source only adds the capability:

```python
class PartsSource(GroupingSource):
    def capabilities(self):
        return dataclasses.replace(super().capabilities(), grouped_parts=True)


print(labels('PREDICT SUM(orders.amount, 0, 30, days) FOR EACH users.(segment, city)', PartsSource()))
```

```text
{('a', 'Paris'): 27.0, ('b', 'Paris'): 13.0}
```

User 1, `('a', 'Paris')`, placed orders 12 and 15 (27), and user 2, `('b', 'Paris')`, placed order 13.
User 3 has no city, so is in no group.
Without `grouped_parts`, the client builds the table from scans, with the same labels.

### Groups across tables

`FOR EACH (users.segment, orders.channel)` groups each order by its user's segment and by its own channel.
The client first needs the membership rows: each order with the group values it reaches.
A source declaring `group_memberships` is asked for them as a `scan` whose `table.membership` is a `Membership`:

```text
Scan(
    table=Relation(
        parts=('__kumo_members_...',),
        membership=Membership(
            summed=Relation(('orders',)),
            key_columns=('order_id',),
            parts=(
                MembershipPart(
                    steps=(MembershipStep(from_columns=('user_id',), table=Relation(('users',)), to_columns=('id',)),),
                    column='segment',
                ),
                MembershipPart(steps=(), column='channel'),
            ),
            columns=('__kumo_member_row', 'segment', 'channel', 'placed'),
            time='placed',
        ),
    ),
    columns=('__kumo_member_row', 'segment', 'channel', 'placed'),
)
```

- `summed` is the table the query aggregates. Read it as any relation, its `derived_time` included.
- `key_columns` names the columns of its key, in order. For a key of one column, `key` gives that column.
- Each `MembershipPart` is one part of the group: follow its `steps` from a summed row, then read its `column`. A part on the summed table itself has no steps.
- Parts whose steps begin with the same step take it together and read their values on the same rows of it, paired row by row. Parts that share no first step combine every value with every value.
- A `MembershipStep` goes from the rows so far to the rows of its `table` whose `to_columns` equal their `from_columns`, column by column in order. It goes up a link or down one alike. For a link of one column, `from_` and `to` give its two columns.
- `time` is the summed table's time column, where it has one.
- `columns` names the answer's columns, in order.

If an order is linked to a promotion by a separate dated row, the model
can see the link only after both rows are available. Duplicate links count
once, from the first complete path. The order date still determines which
answer window counts the sale and when a group first qualifies as an
example. The client builds these memberships locally because the provider
request carries only the summed row's date. It also uses local reads when
it cannot rule out missing dates on a path.

A key or a link of several columns is sent only to a source declaring `group_member_paths` ([below](#groups-across-tables-read-in-full-by-the-source)).
`key`, `from_` and `to` raise a `ValueError` for several columns.

The answer has one row for each summed row and each combination of part values it reaches, each row once:

| Column | Type | Holds |
|---|---|---|
| The first, one per key column, here `__kumo_member_row` | The key column's own | The summed row's key |
| One per part, here `segment` and `channel` | The part column's own | The part's value |
| The last, where `time` is given, here `placed` | The time column's own | The summed row's time, as stored |

Each step is an inner join: a null in a link's column, or a link naming no row, reaches nothing.
Leave out a summed row with a null in a key column or, where `time` is given, a null date, and a combination with a null part value.
Then answer the scan as any other.

Paired parts, as an example: if a link table `sale_promotions` holds two rows for sale 1, `(promotion 1, web)` and `(promotion 2, app)`, the parts `sale_promotions.promotion_id` and `sale_promotions.channel` give sale 1 the rows `(1, 1, web)` and `(1, 2, app)`.
They do not give `(1, 1, app)` or `(1, 2, web)`.

```python
def members(rows):
    """Each summed row with each combination of part values it reaches, once."""
    held = {name: table.to_pylist() for name, table in TABLES.items()}
    parts = {at: (part.steps, part.column) for at, part in enumerate(rows.parts)}
    found = set()
    for row in held[rows.summed.table]:
        time = (row[rows.time],) if rows.time is not None else ()
        if row[rows.key] is None or None in time:
            continue  # A summed row with no key or no date makes no row.
        for values in reached(held, row, parts):
            found.add((row[rows.key], *(values[at] for at in parts), *time))
    read = [(rows.summed, rows.key)]
    read += [(part.steps[-1].table if part.steps else rows.summed, part.column) for part in rows.parts]
    read += [(rows.summed, rows.time)] if rows.time is not None else []
    types = [TABLES[table.table].schema.field(column).type for table, column in read]
    schema = pa.schema(list(zip(rows.columns, types)))
    return pa.Table.from_pylist([dict(zip(rows.columns, one)) for one in found], schema=schema)


def reached(held, row, parts):
    """Each combination of the values `parts` reach from `row`, by part.

    Parts whose next step is the same take it together, so they read their values on
    the same rows of it; parts taking different steps combine every value with every value.
    """
    combinations = [{at: row[column] for at, (steps, column) in parts.items() if not steps}]
    if None in combinations[0].values():
        return []
    ahead = {}
    for at, (steps, column) in parts.items():
        if steps:
            ahead.setdefault(steps[0], {})[at] = (steps[1:], column)
    for step, rest in ahead.items():  # An inner join: a null or unmatched link reaches nothing.
        key = row[step.from_]
        linked = [one for one in held[step.table.table] if key is not None and one[step.to] == key]
        found = [values for one in linked for values in reached(held, one, rest)]
        combinations = [{**done, **values} for done in combinations for values in found]
    return combinations


class MembershipSource(InMemorySource):
    def capabilities(self):
        return dataclasses.replace(super().capabilities(), group_memberships=True)

    def answer(self, request, expected):
        if isinstance(request, Scan) and request.table.membership is not None:
            return scanned(members(request.table.membership), request)
        return super().answer(request, expected)


print(
    labels(
        'PREDICT SUM(orders.amount, 0, 30, days) FOR EACH (users.segment, orders.channel)',
        MembershipSource(),
    )
)
```

```text
{('a', 'app'): 0.0, ('a', 'web'): 26.0, ('b', 'app'): 13.0, ('b', 'web'): 0.0}
```

Users 1 and 3 are in segment `a`, and user 2 in segment `b`.
Orders 12 and 14, by users 1 and 3, are web orders (26), and order 13, by user 2, is an app order.
The other two groups have orders, but none in the window.

The client builds the table of groups from these rows itself.
Without `group_memberships`, the client builds the rows from its own scans, with the same labels.
Either way it holds one row per summed row and group in memory ([Limits](limits.md#groups-across-tables)).

### Groups across tables, read in full by the source

A source can also answer every read of the membership rows, so the client never holds them.
It declares `group_member_reads` beside `group_memberships` and `grouped_relations`, and `grouped_parts` for a group of several parts.

| The source declares | It is sent | The client holds |
|---|---|---|
| None of these | Scans of its tables | The membership rows and the table of groups |
| `group_memberships` | One `scan` of the membership rows | The membership rows and the table of groups |
| `group_memberships`, `group_member_reads` and `grouped_relations`, with `grouped_parts` for several parts | One grouped `scan` of the membership relation, then seeded `neighbors` and `lookup` of its rows | The table of groups |

On the full route the source reads the membership relation as a table of the rows above, and answers each read of it as it answers a table's:

- The table of groups is one `scan` of a `Grouped` whose one side is the membership relation, its rows the members. Its columns are the parts, `__kumo_rows` and `__kumo_first`. Answer one row per combination, with how many membership rows hold it and their earliest date.
- The rows of given groups come as `neighbors` keyed by the group's columns, and the rows of given summed rows as `neighbors` keyed by the summed row's key columns, here `__kumo_member_row`. Each carries its window, `per_seed` and order, as for a dated table.
- A `lookup` is keyed by the summed row's key columns and the group's columns. Answer it as a `lookup` of a table.
- A `scan` of the membership rows with no seeds is never sent.

For example, a shop of sales, customers and promotions, grouped by `(customers.gender, sale_promotions.promotion_id)`:

```text
membership rows (sale, gender, promotion, date)
    (1, F, 1, 2023-11-22)  (1, F, 2, 2023-11-22)  (2, M, 2, 2024-02-10)
    (3, F, 1, 2024-02-20)  (3, F, 2, 2024-02-20)  (5, F, 1, 2024-03-11)
the grouped scan (gender, promotion, __kumo_rows, __kumo_first)
    (F, 1, 3, 2023-11-22)  (F, 2, 2, 2023-11-22)  (M, 2, 1, 2024-02-10)
neighbors by group, one row a seed, newest first, up to each seed's end
    (F, 1) to 2024-03-01: sale 3    (F, 2) to 2024-03-01: sale 3    (M, 2) to 2024-01-31: none
neighbors by sale, up to 2024-03-01
    sale 3: (3, F, 1) and (3, F, 2)    sale 4: none
```

Sale 4 had no promotion, so it has no row.

The client takes this route only where it counted the keys of the summed table and of each table on the paths, and found none repeated.
`Schema.from_source` counts them unless `check_keys=False`.
A part that is a time stored as text keeps the route above too.
A source that declares only `group_memberships` keeps the route above: one `scan` of the membership rows, which the client holds.
The built-in DuckDB, SQLite, Postgres, Databricks and Snowflake sources all declare `group_member_reads`.

A summed table keyed by several columns, or a path up a link of several columns, takes this route only where the source also declares `group_member_paths`.
The source is then sent such a key or link by its columns: `key_columns`, `from_columns` and `to_columns` hold several names.
The answer has one column for each key column, named by `columns` in order.
A path down a link of several columns is not sent: the client builds the rows from its own reads.
A source that does not declare `group_member_paths` is never sent several columns, and the client builds such rows from its own reads, with the same labels.
No built-in source declares `group_member_paths`.

### Fields not sent today

`Grouped.cutoff`, `Grouped.stored` and `Relation.mask` are part of the request types, but the client does not send them today.
A source declaring `grouped_relations` honours them where they are sent:

- `cutoff` counts only the member rows at or before it, a time in nanoseconds with no zone. `stored` is the same time as the column stores it, for a source comparing stored text.
- `mask`, a `Masked`, reads its `column` as null wherever its `filter` does not hold exactly. Its `columns` names every column of the relation, in order.

### In Java

A Java source gets the same requests as records of `DataRequest`: `Grouped`, `GroupedSide`, `GroupedPart`, `Masked`, `Membership`, `MembershipPart` and `MembershipStep`.
Their fields have the same names in camel case, such as `binaryOrder` and `keyColumns`, and `MembershipStep`'s `from_` is `from()`.
`Membership.key()`, `MembershipStep.from()` and `to()` throw an `IllegalStateException` for several columns.
`Relation.group()`, `mask()` and `membership()`, `Grouped.stored()` and `Membership.time()` are `Optional`, and `Grouped.cutoff()` is an `OptionalLong`.
A source declares the capabilities with `Capabilities.builder().groupedRelations(true)`, `.groupedParts(true)`, `.groupMemberships(true)`, `.groupMemberReads(true)` and `.groupMemberPaths(true)`.

## Describe answers

Each `describe` request asks for one part of the catalog, for the tables it names, or every table when it names none.

| Part | One row per | Columns |
|---|---|---|
| `tables` | table | `table` |
| `columns` | column of the one table named, in order | `name`, `type` (the source's own type name, shown in messages), `not_null`, `primary_key` |
| `keys` | key the table declares | `kind` (`primary`, `unique` or `foreign`), `columns` (a list) |
| `foreign_keys` | column pair of each foreign key | `key` (a number naming the key), `referenced_table`, `columns`, `referenced_columns` |
| `namespace` | part of the namespace a one-part table name is read in, outermost first | `name` |

The columns answer may also include an optional string column `dtype`, using the core's logical type names, such as `bool`. The `type` field is the source's descriptive type name; a generic source returning `type="BOOLEAN"` alone does not override integer Arrow storage. Declare `dtype="bool"` when integer-backed values are boolean: zero is false, nonzero is true, and null remains null. Integer flags left as integers use comparisons such as `weekend = 1`. Python can also explicitly set `schema['events']['weekend'].dtype = 'bool'` before querying.

An empty answer is valid for `keys`, `foreign_keys` and `namespace`.
A source that declares no primary or foreign keys, such as Trino, still works: name the keys, time columns and relationships when building the schema, as the example does.
Keys and time columns given to `Schema.from_source` override what the source declares, and relationships given replace them.

## Describing the source

Beyond the requests it answers, `Capabilities` describes the source to the client.
Each default is a plain source of tables, so a source declares only what differs.

| Python | Java | Declares |
|---|---|---|
| `namespace` | `namespace` | The namespace a table named by one part is read under, outermost first |
| `ask_namespace_first` | `askNamespaceFirst` | Ask the source its namespace (`describe` of `namespace`, answered in full) before reading a table named by one part |
| `retry_upper_case_names` | `retryUpperCaseNames` | Try a table the catalog does not find again upper-cased |
| `column_types_are_affinities` | `columnTypesAreAffinities` | A column's declared type is only an affinity; its type is read from its values |
| `reread_tables_every_run` | `rereadTablesEveryRun` | Each run reads the tables as they stand, not as a given schema holds them |
| `engine` | `engine` | The database engine, by the name messages use (`duckdb`, `sqlite`, `postgres`, `databricks`, `snowflake`); its semantic models are read in that engine's SQL |
| `semantic_model` | `semanticModel` | The semantic model the source is read through: its name, and whether its expressions are trusted |
| `derived_relations` | `derivedRelations` | The source reads a derived relation (`Relation.columns`, `Relation.filter`) |
| `grouped_relations` | `groupedRelations` | The source builds a table of groups on one column (`Relation.group`); see [Tables of groups](#tables-of-groups) |
| `grouped_parts` | `groupedParts` | With `grouped_relations`, the source also builds a table of groups of several columns (`Grouped.parts`) |
| `group_memberships` | `groupMemberships` | The source builds the membership rows of a group across tables (`Relation.membership`) |
| `group_member_reads` | `groupMemberReads` | With `group_memberships` and `grouped_relations`, the source answers every read of the membership rows, so the client never holds them |
| `group_member_paths` | `groupMemberPaths` | With `group_member_reads`, the source also reads membership rows whose key, or a link a path goes up, has several columns |
| `derived_times` | `derivedTimes` | The source computes a typed `DerivedTimeColumn`, including links and missing values |
| `join_paths` | `joinPaths` | The source answers exact `PathTotals` for all hops and each seed's window |
| `text_times` | `textTimes` | How the client reads a time stored as text |
| `index_advice` | `indexAdvice` | Which indexes serve the sampler's reads, for its warning of missing ones |
| `sample_by_row_count` | `sampleByRowCount` | Size a sample by the table's rows, which the client counts first |
| `sample_by_key_type` | `sampleByKeyType` | Order a seeded sample by the key's data type, which the client names |
| `neighbor_lookback` | `neighborLookback` | Limit neighbor history using the table's average event rate |
| `keys_optional` | `keysOptional` | Read a failed read of declared keys as no declared keys |
| `key_enforcement` | `keyEnforcement` | The catalog answers which tables enforce their keys |
| `compares_stored_times` | `comparesStoredTimes` | Compare a window's bounds with the stored text of its column |
| `nan_is_missing` | `nanIsMissing` | Read a NaN as missing, and `-0.0` as `0.0` |
| `opaque_vendor` | `opaqueVendor` | The vendor whose opaque Arrow extension types the source hands over |
| `fallback_text_order` | `fallbackTextOrder` | How the source compares text, where the fallback compares it by its bytes; needed only by a source that also answers a request comparing text itself |

A built-in source's `capabilities()` returns what its engine declares, in the same type.

Leave `neighbor_lookback` disabled to keep older purchases for customers who
buy infrequently. Databricks and Snowflake apply each customer's time cutoff
before selecting the most recent rows up to the requested limit. A busy
table can have years of gaps for an individual customer.

For every source, the client parses text dates before applying time
bounds, window filters or ordering. A purchase at `2024-01-31 20:00-05:00`
belongs to February in UTC. The parsed copy stays out of the model when
the original date is a feature, even if you exclude that feature. Keys
keep their original values.

On large tables, use a native date or timestamp column to keep time
filters at the source. Parsing text, including a declared format, can
require extra reads and transfer more rows. The `compares_stored_times`
flag controls how the client spells a bound for a source that compares
stored values. For grouped queries, the client can verify the date
column one page at a time and let DuckDB or SQLite compare uniform ISO
dates without offsets. Other text dates use local comparisons.

Raw scans are bounded by the source's fallback row and byte limits,
or by available host memory when no explicit limits are declared. The byte
allowance includes concatenation and parsing, and accounts for data already
held by the surrounding fallback request. A refused scan reports the limit
it exceeded.

## Filters

For equality and `IN` filters on text or categorical columns, the SDK checks
each value against rows visible to the connector, across all dates. A text
lookup can confirm a match when the source supports the filter. If a lookup
cannot confirm every value, the SDK can stream that column within the
source's fallback limits. A limit error leaves the result unknown. Only a
complete check can report an absent value. A text error can show up to five
visible spellings that differ only in case or surrounding spaces.

A `scan` or `sample_entities` carries the conditions its rows must meet; all of them hold.

**Always applied.** `NotNull` reaches every source, which applies it: the client relies on the rows it gets meeting it.

**Keys and times, where declared.** Where the client answers a request in memory from a scan, the scan carries `KeyIn` (the row's key is one of a key set's) only to a source declaring `In`, and `TimeRange` only to one declaring `Compare`.
A source declaring neither is scanned whole, as before, and the client keeps the rows it needs itself.
A key set, a `KeyIn`'s or a `neighbors` or `lookup`'s seeds, can be read as often as a source needs: each read of its Python `reader` or call to Java `openReader()` is a new stream of every row, from the first, independent of any other.

Java `reader()` keeps the same cursor as in 2.0.0, so existing batch loops continue to
advance and terminate. Use `openReader()` when reading the keys again or holding multiple
independent readers:

```java
try (var reader = keys.openReader()) {
  while (reader.loadNextBatch()) {
    var batch = reader.getVectorSchemaRoot();
    // Read this batch before advancing the same reader.
  }
}
```

**Applied where declared.** Value filters reach a source only where it declares their kind in `Capabilities.filters`: comparisons (`Compare`), `In`, `IsNull`, `OR` (`AnyOf`), `AND` (`AllOf`), and the window check `HasRows`.
A `HasRows` holds for a row whose `column` is the `key` of at least `at_least` rows of its `table` meeting its `filters`.
Along a route of several tables it is nested: its `filters` hold another `HasRows` for the next table on the route, whose `column` is a column of the table the outer one reads.
Writing each filter in `filters` as its own condition, as for the row's own filters, answers the nested form.
For row-returning scans and samples, the client applies every value filter itself to the rows it gets, so a source may return more rows than a value filter holds for, but never fewer. Aggregate answers require exact filters: rows already counted cannot be corrected locally.
A source whose engine cannot write a value may leave that filter out, which only widens its read.
Declaring a kind the engine handles makes a selective query read fewer rows.

## Rows with no date

The client leaves out a dated table's rows whose date is empty, as in memory ([Date rules](date-rules.md#rows-with-no-date)).
When the schema is built with its keys checked, it counts them once per table, by a `count_rows` with an `IsNull` filter on the time column.
It asks only a source that declares `count_rows` in `Capabilities.optional` and the `IsNull` filter.
From any other source it leaves such rows out as each read returns them, and does not read a route through a dated table in one `PathTotals` request.

A source that cannot count them is sent no read for them.
Where a read the run already makes meets such a row, the run says so once per table, under `FRAME_SCHEMA`: `orders: the rows with no placed were left out and not counted, because the source cannot count rows with no value. Such rows count for no entity.`
A source that answers reads windowed by the date itself never returns such rows, so nothing is said there.
The report of unlinked rows still counts a row with no date, as in memory: a sale with neither a product code nor a date is counted under `UNLINKED_ROWS` on every source.

## Large key sets

With a key limit (`max_keys_per_request` in Python, `maxKeysPerRequest` in Java), a `neighbors` or `lookup` with more seeds reaches the source as several requests of at most that many seeds each.
Each seed's rows carry the seed's own batch position, so the client joins the answers, in order, into the request's one answer.

## Errors

A source's exception fails the operation with `PROVIDER_ERROR`.
A source may also override `failure(error)`, returning a `ProviderFailure` with the SQLSTATE, vendor code, error class and message it reads from its error, and the `FailureFacts` it means, such as a table not found or access denied; by default, the client reads a database driver's `sqlstate` and `vendor_code` attributes (Java: a `SQLException`'s state and vendor code).
Python builds facts by keyword, `FailureFacts(not_found=True)`, and Java with `FailureFacts.builder().notFound().build()`.
A built-in source refuses a request its database's SQL cannot answer with the client's own error, which the operation fails with.
The message is kept internal and never shown to end users.

## Values

Each value in a request is a `Value`: a plain value of each language, `value`, with the Arrow `type` the client holds it as, such as `int64` or `timestamp[us, tz=UTC]`.
The type is what lets a source write the value exactly in its own SQL: an integer's width and sign, a decimal's precision and scale, a timestamp's unit and zone, and the type of a null.

| Value | Python | Java |
|---|---|---|
| Nulls | `None` | `null` |
| Integers | `int` | `Byte`, `Short`, `Integer`, `Long` by width; an unsigned one in the next wider type, and an unsigned 64-bit one a `BigInteger` |
| Floats | `float` | `Double`, `Float` |
| Decimals | `Decimal` | `BigDecimal` |
| Text, bytes | `str`, `bytes` | `String`, `byte[]` |
| Dates | `datetime.date` | `LocalDate` |
| Timestamps without a zone, a wall clock | `datetime.datetime` | `LocalDateTime` |
| Timestamps with a zone, an instant | `datetime.datetime` in that zone | `Instant`, its zone in its `type` |
| Durations | `datetime.timedelta` | `Duration` |
| Times of day | `datetime.time` | `LocalTime` |

Every value is exact.
A nanosecond timestamp or duration is a `pandas.Timestamp` or `pandas.Timedelta`, which are `datetime.datetime` and `datetime.timedelta` keeping nanoseconds, and a time of day with nanoseconds is a `pandas.Timedelta` since midnight.
A date or timestamp outside the years `datetime` holds, 1 to 9999, is a `numpy.datetime64`.
So a time bound is never shifted, and a source never reads fewer rows than a filter holds for.

The library reads a source's `capabilities()` once as each operation starts, then calls `answer()` from the thread that runs the operation, one request at a time.
It never closes the source, and a source, or a schema over one, cannot be pickled or saved.

## Scoring values

Use the same meaning for each column in training and scoring. Convert text
such as `"false"` to a Boolean using the source's definitions. For a date
such as `"2026-01-04"`, decide which time and time zone it represents before
converting it to a timestamp. Timestamps with different time zones preserve
the same instant. A timestamp without a zone is treated as UTC for scoring.
An integer amount can accept cents when both inputs keep their precision.
Leave missing feature values empty.

Keep integer IDs as integers from the first read. For example, storing
`9007199254740993` as a double can turn it into the adjacent customer's ID,
`9007199254740992`. For integer keys the client rejects floating-point IDs
with a fractional part or an absolute value of at least `2^24` for float32
or `2^53` for float64. Read the original ID again. Converting an already
rounded value back to an integer cannot recover it. Avoid mixing large
float32 keys with other types in one list. The client rejects the mix
when conversion would hide the original precision.

## Numbers stored as text

Changing a column's semantic type does not parse its values. To use a text
amount in a sum, review it before building the schema. Imports stay unchanged.

```python
import pandas as pd
from sdm_client import NumericConversion

sales = pd.DataFrame({"Amount": ["12.5", None, "bad", "-2.50"]})
review = NumericConversion(sales["Amount"])
print(review.preview())
```

Two amounts convert exactly. The blank stays missing. Row offset 2 contains
`"bad"`. Correct it and review again, or explicitly accept that this amount
will be missing. Keep the original table for corrections.

```python
clean = sales.assign(Amount=review.accept(allow_missing=True))
assert clean["Amount"].sum() == 10.0
```

`accept()` returns a new float64 column. It refuses unapproved losses.
`allow_missing=True` covers rejected text, including nonfinite values and
overflow. `allow_rounding=True` separately allows loss of precision.
For example, float64 cannot store `0.1` or `9007199254740993` exactly.
Keep IDs as text and use integer cents when amounts must be exact.

The preview shows totals and up to five examples per kind of loss.
`review.rejected` and `review.rounded` keep every affected value by
zero-based position, even with duplicate index labels. They may contain
sensitive data. Preview and acceptance reuse the parsed values. If the input
changes or rows move, create a new review.

Java accepts an Arrow text vector. Keep the original vector unchanged and
close the new vector after use.

```java
var review = new NumericConversion(amounts);
System.out.println(review.preview());
boolean allowMissing = true;
boolean allowRounding = false;
try (var clean = review.accept(allocator, allowMissing, allowRounding)) {
  // Use the accepted vector in the new table.
}
```

Use `rejected()` and `rounded()` for the complete Java reports. Both clients
accept signed decimals and scientific notation with surrounding whitespace.
Nulls and whitespace-only fields stay missing. For SQL or a custom Source,
prepare the column before exposing it to the SDK. Use the same approved
float64 values for statistics, sampling and scoring. For batched inputs,
retain each batch identifier with its report. The helper never updates
a database or reads additional rows.

## Infinite values

Dividing profit by zero hours can produce `+inf` or `-inf`.
The client stops before sending a numeric prediction request and names the first
affected column and the count in that batch. For example, if two stores have
infinite rates and another rate is missing, the count is two. The count covers
selected cells, so a value sampled for several examples can occur more than once.
A total also checks the amounts in its window after filtering. Opposite infinities
cannot cancel and leave an unexplained missing answer.

Fix the calculation when possible. For example, if the rate is undefined for
zero hours, use `profit / NULLIF(hours, 0)` in a SQL view. To treat existing
infinite values as missing, clean the column explicitly before building the
schema. Use the same cleaned data for statistics, training and scoring.

```python
from sdm_client import replace_infinities

stores["ProfitPerHour"], changed = replace_infinities(stores["ProfitPerHour"])
print(len(changed))
```

`changed` contains the original signed values and index entries in row order.
Use store IDs as the index to identify the stores. The function accepts a
floating-point Series and leaves the input, finite values, nulls and NaNs alone.

In Java, call `Readers.replaceInfinitiesInPlace(rates)` on a nullable
`Float4Vector` or `Float8Vector` you own. It replaces infinities with nulls and
returns a map from zero-based row offsets to the original signed values.
For a custom Source, apply the same conversion to each batch before computing
statistics or returning values. Keep the batch identifier with each report.

Reading raw data or inspecting metadata does not trigger a full-table check.
A count of distinct source values still uses the original data unless you
clean it first. Missing target values can make examples unusable, so review
the replacements before training.
