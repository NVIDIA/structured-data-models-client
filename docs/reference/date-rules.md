<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Date and timestamp rules

These are the maintained Rust reader contracts, not instructions to reproduce pandas parsing.
Python/Java adapt input types; Rust decides date meaning using explicit host facts and provider capabilities.
Older pandas investigations remain in Git history at `0b3afe8fa:docs/design/date-rules.md`.

## Which rules apply?

| Input | Rule owner |
|---|---|
| Text time columns | [`sdm-engine` text reader](../../rust/crates/sdm-engine/src/time/text.rs), with the formats and column-order rules below |
| Time-column selection and inference | [`sdm-schema`](../../rust/crates/sdm-schema/src/infer.rs), using the text reader and bounded inference rules |
| PQL date literals | [`sdm-pql` date reader](../../rust/crates/sdm-pql/src/dates.rs), reached through [`sdm-core`](../../rust/crates/sdm-core/src/pql.rs) |
| Already typed Arrow timestamps | Their declared unit and timezone; no text guessing |
| Provider data | The provider's declared `text_times` capability, never a guess based on connector name |
| `anchor_time` given as text in Python | `pandas.Timestamp`, in the client: `'2024-07-11'` is that timestamp, and text it reads as no date, such as `'soon'`, is refused |
| `context_anchor_time` given as text in Python | As `anchor_time` is: `pandas.Timestamp`, in the client; `'entity'` keeps its meaning |

A string column is not automatically a timestamp merely because its values resemble dates.
Timestamp inference and declared timestamp roles decide whether these conversions apply.

## Explicit column formats

Supply `timestamp_formats` to `Schema.from_data` or `Schema.from_source` to
specify the representation of a clock. For example,
`timestamp_formats={'orders': {'placed': '%d/%m/%Y'}}` reads
`03/04/2024` as April 3. The pattern `%m/%d/%Y` reads the same value as
March 4. For a linked clock, configure the parent column that holds the value.
To update a format, assign `schema['orders']['placed'].timestamp_format`.
Assign `None` to restore the default reader.

Calendar formats use strftime-style fields. Use `%f` for fractional seconds,
`%z` for offsets such as `+0130`, and `%:z` for `+01:30`.
An offset selects the UTC instant. For numeric values, specify a Unix epoch
unit of `s`, `ms`, `us`, or `ns`. Negative counts precede the epoch.
A fractional count must resolve to a whole number of nanoseconds.
Missing cells retain their missing value. An invalid value reports its
column, format and an example when the query reads it.

PQL date predicates use the parsed timestamps, including predicates on a
related parent column and on its minimum or maximum. For example,
`Sales.PurchasedAt > 2024-03-01` compares instants even when the source stores
Unix seconds. A primary key that also supplies a clock keeps its original
identity for key lookups and comparisons.

In Java, use `FromSourceOptions.builder().timestampFormat(table, column, format)`
or `schema.withTimestampFormat(table, column, format)`. The latter returns an
edited schema. Retrieve its setting with `Column.timestampFormat()`.

## Several dates, and dates on linked tables

`time_columns={'Sales': ['OrderDate', 'ShipDate']}` gives a table several
dates. The first says when a row is known. Each later one is blank on a row
while it is after the example's anchor. A later date outside the years 1677
to 2262 is always blank, and its row stays. A window over such a table names the
date it counts by with `ON`, as in `COUNT(Sales.*, 0, 30, days ON
Sales.ShipDate)`. In Java, use `FromSourceOptions.builder().timeColumns("Sales",
"OrderDate", "ShipDate")` or `schema.withTimeColumns("Sales", "OrderDate",
"ShipDate")`.

A table with no date of its own can count by a date of a linked table. The
window names that date with `ON`, and can carry the path to it:
`SUM(Sales.Amount, 0, 30, days ON Sales.OrderDateKey -> Dates.DateKey ->
Dates.Date)`. The dotted form `time_columns={'Sales': 'OrderDateKey.Date'}` is
not read: it is refused as a column the table does not hold.
[Writing a query across tables](queries.md#the-date-a-window-counts-by) gives
the rules for `ON`.

Every parent key on the way must be unique in the current source data,
including when `check_keys=False` was used at schema creation. Repeated
parent keys are refused with the written path and the parent key named; no
parent row is chosen by ordering or by the earliest date.

Missing links, unmatched keys and missing parent dates leave a row without a
time, and the run leaves it out. `TIME_VALUES_UNREAD` reports the affected
rows and the table's total rows. Linked date text that does not read as a
date is refused as `INVALID_REQUEST`, naming the column and an example value.

Target windows exclude their lower endpoint and include their upper endpoint.
Linked clocks use the same precision and UTC instants as inline clocks;
history supplied to the model includes only rows at or before its anchor.
A timestamp with a time zone is read as its UTC instant. Internally, the
client compares UTC timestamps without a zone. Prediction windows report
the same instants in UTC, including nanoseconds when the source retains them.
Dates start at midnight and timestamps without a zone keep their clock time.
SQL transports that store microsecond timestamps cannot recover nanoseconds
discarded before the client reads them.

## Rows with no date

A row of a dated table whose date is empty is left out of the labels and of
the model's input, in memory and on a database. The run says how many, under
`FRAME_SCHEMA`: `[orders: 2 of 60 rows dropped (2 with no time)]`. On a
database the rows are counted once per table. A source that cannot count them
says instead that they were left out and not counted.
[Your own source](data-providers.md#rows-with-no-date) says what a source
declares to count them.

An entity whose own date is empty is still answered on a database. In memory
it is refused: its row "had no usable time".

## Whole numbers and far dates

A whole number can be read as a date written `YYYYMMDD`, such as `20240131`.
A number that names no date, such as `20240231`, stops the run with
`INVALID_REQUEST`, naming the column and the value. Leave the cell empty if
the row has no date.

The engine holds dates from the years 1677 to 2262. A row whose first date is
outside them is left out of the run, which goes on: also out of a window that
counts by a later date, and out of a path through its table. A later date
outside them is read as empty, and its row stays. `TIME_VALUES_UNREAD` says how
many rows of which table were left out, and how many dates were read as empty.
This holds for the entity's own table too. Where the first date is held as a
whole number (`YYYYMMDD`), in a set format, or as text that does not read, a
far first date is not yet left out of a window by a later date or of a path.
An entity asked for in `indices` whose own date is out of range is refused:
its row "had no usable time". A table left with no usable date at all is
refused as `Found no valid rows in table 'Sales'`, with a count of the rows
that had no usable time. On a database, the entity's own table left so is
refused as holding no row to sample.

A time outside those years in a column that is not a time column stops a
query only when the model's input would hold it. The refusal,
`VALUE_OUT_OF_RANGE`, names the table and the column: `column
'orders.shipped_at' holds a time past what nanoseconds since the epoch hold,
the years 1677 to 2262`. A far date in a `DATE` column is treated the same
way. On SQLite, and for a column stored as text, the query stops when such a
row is read.

## Check the prediction dates

For a 30-day sales forecast, the default prediction date is the latest sale.
A newer visit used only to filter training examples does not move it. If the
latest sale was October 31 at midnight UTC, the forecast includes sales
after that instant through November 30 at midnight UTC.

Inspect the dates before calling the model. Each forecast step or ranking
candidate has its own entry.

```python
request = query.materialize(indices=[42])
for window in request.prediction_windows:
    print(window.anchor_time, window.inferred_from)
    print(window.start_exclusive, window.end_inclusive)
```

To predict from November 30 instead, set the date when building the request.

```python
request = query.materialize(indices=[42], anchor_time=pd.Timestamp("2026-11-30"))
```

In Java, read `request.predictionWindows()` and set the date with
`.anchorTime(LocalDate.of(2026, 11, 30))` on the materialization options.

All times are UTC. The source is the column that supplied the latest time,
such as `Sales.sold_at`. An explicit date has no source column. A bound outside
the timestamp range is absent. Static queries and requests saved before this
feature have no entries.

The SDK warns if the prediction date is in the future or an inferred forecast
ends entirely in the past. It keeps the dates it shows. An explicit historical
date allows backtesting without a stale forecast warning.

## Prepare monthly totals from separate columns

Suppose March sales were $30, published on April 3. April sales are missing.
Using the publication date as the time column would put $30 in April.
Keep the amount in the source under March and check when that exact value
became available.

The [preparation example](../../examples/local/prepared_monthly_totals.py)
previews one customer across three or more columns named `sales_YYYY_MM`.
It rejects ambiguous names such as `sales_03_04`. Use the same `prefix` for
both calls if your columns have another name.

```python
from examples.local.prepared_monthly_totals import (
    preview_monthly_totals, prepare_monthly_totals,
)

print(preview_monthly_totals(totals))
```

Confirm the dates with the reporting team before preparing the table.
This example requires midnight UTC on the first day of the following month.
A different schedule needs matching prediction windows. Both input tables
have one row per `CustomerKey` and the same monthly columns. Supply numeric
totals in one unit and parsed publication timestamps in `published`. Times
without a zone mean UTC. Use a missing timestamp when availability is unknown.

```python
import pandas as pd
from sdm_client import PredictiveQuery, Relationship, Schema

cutoffs = {
    'sales_2024_02': pd.Timestamp('2024-03-01'),
    'sales_2024_03': pd.Timestamp('2024-04-01'),
    'sales_2024_04': pd.Timestamp('2024-05-01'),
}
sales = prepare_monthly_totals(totals, published, confirmed_cutoffs=cutoffs)
schema = Schema.from_data(
    {'Customers': totals[['CustomerKey']], 'Sales': sales},
    primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleID'},
    relationships=[Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')],
    time_columns={'Sales': 'Cutoff'},
)
query = PredictiveQuery(
    'PREDICT LAST(Sales.Amount, 0, 1, months) FOR EACH Customers.CustomerKey',
    schema,
)
april = query.labels(10, anchor_time=pd.Timestamp('2024-04-01'))
```

Reuse the prepared table. Each row is dated at its own cutoff. March's $30
missed April 1, so its amount stays blank. April's window excludes April 1
and includes May 1. With one total per customer per month, `LAST` skips a
missing answer and keeps a recorded zero. `SUM` would turn both into zero.
Keep the original columns and publication times out of the model inputs.

## Show historical totals beside a monthly forecast

Suppose June 2026 is the last closed month. Two customers in group F spent
$100 and $20 in June. Plot one June actual of $120 for F, followed by separate
predictions for July, August and September.

| Per group | Dates | Values |
| --- | --- | --- |
| History | January 2025 through June 2026 | 18 recorded totals |
| Forecast | July through September 2026 | 3 predictions |

Use the same group membership, sale filters and calendar for both series.
Here `Sales.customer_id` links to `Customers.id` and `Sales.month` is the time
column. It labels the entire sale month with its first day at midnight UTC.
If the source stores transactions, first assign each sale to its business
month. For example, a June 30 sale gets the June 1 label. Use an explicit
close date from the source. A partial July must not move the forecast.

Use existing totals from the reporting system when available. Supply columns
`group`, `month` and `amount`, with one row per group and month. Otherwise
aggregate the same filtered rows in the source or use the
[local example](../../examples/local/monthly_forecast.py) on data frames.

```python
from examples.local.monthly_forecast import sales_totals

actuals = sales_totals(sales[sales.paid == 1], customers, group='gender')
```

For a connected schema or one built from the same frames, use the existing
forecast syntax. Only set June 1 as the anchor once June has closed. This
example assumes continuous recording from October 2024 through June 2026.

```python
import pandas as pd
from sdm_client import KumoRelational, PredictiveQuery
from examples.local.monthly_forecast import monthly_chart

groups = ['F', 'M']
query = PredictiveQuery(
    'PREDICT SUM(Sales.amount WHERE Sales.paid = 1, 0, 1, months) '
    'FORECAST 3 TIMEFRAMES FOR EACH Customers.gender',
    schema,
)
request = query.materialize(
    indices=groups,
    anchor_time=pd.Timestamp('2026-06-01'),
    data_coverage={'Sales': [['2024-10-01', '2026-07-01']]},
)
result = client.predict(request, model=KumoRelational())
chart = monthly_chart(actuals, request, result.to_pandas(), groups=groups,
                      history_months=18)
```

The chart keeps 36 actuals and six forecasts. Its `kind` column distinguishes
`actual` from `forecast`. A missing total stays blank. Supply zero only for a
confirmed zero. Declare gaps in recording through [data coverage](#complete-historical-examples).
The 18-month limit affects only the display. Older rows remain available for
training examples.

Match each result by group ID and forecast step, regardless of row order.
Step 1 ends July 1, the label for July. In Java, use `item.id()` and
`request.predictionWindows().get(Math.toIntExact(item.forecastStep() - 1)).endInclusive()`.

For one total per group for the entire quarter, ask a different question.

```text
PREDICT SUM(Sales.amount WHERE Sales.paid = 1, 0, 3, months)
FOR EACH Customers.gender
```

## Complete historical examples

For a time-window prediction, past examples need recorded data for the whole
answer window. The last sale does not establish when recording stopped. A day
with no sales can be complete, and an unrecorded day cannot be counted as zero.

Pass confirmed recording periods through `data_coverage`:

```python
request = query.materialize(
    indices=[1, 2],
    anchor_time=pd.Timestamp('2024-07-11'),
    data_coverage={'Sales': [['2024-01-01', '2024-07-01']]},
)
```

In Java, use the same values with the existing option builder:

```java
.option("data_coverage", Map.of(
    "Sales", List.of(List.of("2024-01-01", "2024-07-01"))))
```

Each interval includes its start and excludes its end. A date means midnight
UTC. Timestamp strings include `Z` or a UTC offset. The example confirms
recording through all of June 30. Supply separate intervals for known gaps.
Adjacent intervals are combined, and an empty list confirms no available
period. Declare coverage for every table whose rows supply a windowed answer
or condition. This is a statement from the caller, not a check that the client
can infer from individual sales.

Finite recording periods cannot establish a complete unbounded (`-INF`)
history. With confirmed coverage, use a bounded historical condition instead.

For a 30-day answer, the client moves default past examples back to June 1–30
and moves their input cutoffs back with them. The requested forecast still
starts on July 11. Since query windows exclude their start and include their
end, the historical cutoff is one nanosecond before June 1. Future rows are
excluded from that example's model inputs.

Past examples are dated one window apart, from the newest date back. Ask
`context_step` for another step, such as `{'days': 7}` or `{'months': 1}`: one
unit and a whole number from 1. A month step moves by calendar months, and a
forecast's every step walks back by the same step. The newest date does not
move, so an entity or group first seen after it, later than the anchor less the
window's end, gets no past example whatever the step.

With `ASSUMING`, the newest past example is also dated the assumption's window
before the prediction date. So no assumption reads a row after it. Where no
past example is left, the request is refused as too restrictive.

An explicit `context_anchor_time` is preserved if its window is complete and
refused otherwise. In Python it may be a date as text, such as `'2024-06-01'`,
read as `anchor_time` is. If no complete period exists, materialization stops. If
coverage is missing for some tables, the client warns, checks every interval
you supplied and keeps examples within the observed target history. It does
not infer missing records from days without sales. Default month steps use
calendar months when all periods are confirmed. Otherwise the existing step
size is preserved. Neither mode changes the windows specified by the query.

`accuracy_report()` also checks the period used to score the model. By
default it chooses the latest date whose answer and condition windows fit
within the confirmed intervals. This includes periods with no sales.
If no complete window fits, or a requested `anchor_time` crosses a gap,
the report stops before calling the model. It never moves an explicit date.
A time filter on a static target also fixes the prediction date. For example,
when scoring a customer attribute for people who bought something last month,
the model only sees purchases through the scoring date.
If a table lacks coverage, the report warns that answers may be incomplete.
It uses the usual date based on observed events as the upper limit for the
default and still checks every known interval.

`labels()` warns under `ANCHOR_AFTER_DATA` where its anchor is after the
latest time in the data, in the words `materialize()` uses. It warns too where
its window ends after that time, since such labels count only the data up to
then.

## The core's text formats

### Accepted shapes

Surrounding Unicode whitespace is removed; digits must be ASCII.
A missing or blank value holds no time.
Every nonblank value must match one complete format:

| Part | Accepted spelling |
|---|---|
| Year-first date | `YYYY-MM-DD` or `YYYY/MM/DD`, with a four-digit year and two-digit month/day |
| Day/month-first date | One- or two-digit day/month, two- to four-digit year; `/` or `-`, using the same separator twice |
| Optional time | Space or `T`, then `HH:MM`, optional `:SS`, optional fraction of one to nine digits; the hour may have one digit after a day/month-first date |
| Optional zone after time | `Z`, `UTC`, `GMT`, `+HH`, `+HHMM`, `+HH:MM`, or the negative offsets; optionally separated by one space |

Fields must name a valid calendar date and time: hour 0–23, minute/second 0–59, offset strictly less than one day with minutes 0–59.
The written year and resulting UTC year must both be 1–9999.
Unzoned values mean UTC; zoned values preserve the instant.
Two-digit years fall between 50 years before and 49 years after the run's UTC year supplied by `HostFacts.now`.
Three- or four-digit years mean the year written.

Reject words such as `March 3 2020`, `now` or `NaT`, packed dates, dotted dates, short year-first fields, mixed separators, impossible dates, leap seconds, fractions longer than nine digits, other zone names and year zero.
This is deliberately narrower and more deterministic than historical pandas/dateutil fallback parsing.

### Day or month first

Across values in the day/month-first shape, some first field above 12 and no second field above 12 means day first; the reverse means month first.
Otherwise the order is undecided.
An undecided value is accepted only if both orders give the same date, such as `05/05/2024`; `02/01/2024` is refused with `text_time_order`.
Year-first values do not depend on that decision.
The relevant values are the fetched column for materialization, the preview for time-column selection, and nonempty text values within the first 100 sampled rows for inference scoring.
Day-first inference can emit `DATES_READ_DAY_FIRST`, using `%y` for a two-digit year.

### Provider and inference behavior

| Reading | Behavior |
|---|---|
| `TextTimes::ValueByValue` materialization | Fixed format list; mixed offsets or mixed zoned/unzoned values are refused with `text_time_zones`. |
| `TextTimes::ClientRules` and in-memory frame materialization | Same formats and order rules, but normalize mixed offsets to UTC. |
| Time-column selection | Preview normalized to UTC; invalid/ambiguous text is refused when the selection needs that column's first time. |
| Inference score | 0.3 for a time-like name plus the readable share of nonempty text values within the first 100 sampled rows; timestamp threshold 1.0. |

Inference compares the least-readable date ordering with the share readable in either ordering; a difference that changes the type decision is refused rather than guessed.
Values outside the supported formats do not contribute to the readable share.
They can therefore leave a column as ordinary text; mixed offsets are refused in this score path.
Under a name that does not suggest time, unshaped text such as a part code is not counted as a timestamp.
Materialization reports unsupported formats as `text_time`, ambiguous order as `text_time_order`, and incompatible offsets as `text_time_zones`, using `UNSUPPORTED_REQUEST`.
Unread blank time rows may be dropped with `TIME_VALUES_UNREAD`; null-key/time sanitization is a separate graph-preparation policy.

## The PQL literal rules

These retain the rule identifiers used in reader comments and regression cases.
They differ from text-column parsing: `01/02/2024` means January 2 in a query literal but is ambiguous as a text-column value.

| Rule | Meaning |
|---|---|
| D1 | Three digit runs with one repeated `/`, `-` or `.` separator; optional space followed by three `:`-separated time fields. |
| D2 | First field above 31 or at least three digits means year first; otherwise above 12 means day first; otherwise month first. |
| D4 | A day-first literal emits `DATE_LITERAL_DAY_FIRST` when its format can be named: four-digit final year, one/two-digit month and time fields. Years below 1000 warn only when the host reports zero-padded `strftime` years. |
| D5 | If no date field has three digits and the year is below 100, place it in the 100-year window around the host's current local year; use UTC when no local zone is supplied. Missing required clock facts cannot silently guess the year. |
| D6 | Hour 0–23, minute/second 0–59; no fraction or timezone suffix in this literal grammar. |
| D7 | Year zero is accepted only as first field `0000`, followed by one/two-digit month/day and, if present, one/two-digit time fields. |
| D8 | Any digit run of five or more is refused before parsing, with `INVALID_REQUEST` and `date_literal_packed`; diagnostics name the span, not the literal's content. |
| D9 | Impossible dates, two date fields of at least three digits, years above 9999 and values outside a declared host date-literal range are refused. |

A day-first warning is emitted once per literal in its validation run.
The current year is read per run, not cached at import time.
Historical packed-date and natural-language behavior is intentionally unsupported.

## Timezone and range ownership

The core resolves named zones through host-specified directories, then its bundled database; typed zoned timestamps already identify instants.
Default text parsing admits only UTC/GMT and explicit offsets. An explicit format can use `%Q` for an IANA zone such as `America/New_York`. A local time that repeats or does not exist at a daylight-saving transition is rejected unless a matching explicit offset identifies the instant. Conflicting zone and offset values are rejected.
Arrow conversion checks the range of the requested unit; the text reader's calendar range does not promise that every year fits signed nanoseconds.
PQL additionally honors `HostFacts.date_literal_range` where a host representation is narrower.

Regression coverage: [`text_times.rs`](../../rust/crates/sdm-engine/tests/text_times.rs), [`PQL date cases`](../../rust/crates/sdm-pql/tests/dates.rs) and [`materialization tests`](../../rust/crates/sdm-core/tests/materialize.rs).
Do not refresh expected vectors merely to make a dependency change pass.
