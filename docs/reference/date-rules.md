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

## Time columns read through relationships

`time_columns={'Sales': 'OrderDateKey.Date'}` reads each sale's time from
the `Date` column of the parent reached by `OrderDateKey`. A longer path,
such as `OrderDateKey.DateKey.Date`, follows each declared relationship in order.
The Sales table does not need an inline timestamp.

Every parent key on the path must be unique in the current source data,
including when `check_keys=False` was used at schema creation. Repeated
parent keys are refused with the path and parent key named; no parent row
is chosen by ordering or by the earliest date.

Missing links, unmatched keys, missing parent dates and invalid numeric
`YYYYMMDD` dates leave a fact without a time. `TIME_VALUES_UNREAD` reports
the affected source fact rows and total source rows for each path.
Malformed linked date text is refused as `INVALID_REQUEST`, naming the
fact's dotted time path and asking for explicitly parsed timestamps.

Target windows exclude their lower endpoint and include their upper endpoint.
Linked clocks use the same precision and UTC instants as inline clocks;
history supplied to the model includes only rows at or before its anchor.
SQL transports that store microsecond timestamps cannot recover nanoseconds
discarded before the client reads them.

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

An explicit `context_anchor_time` is preserved if its window is complete and
refused otherwise. If no complete period exists, materialization stops. If
coverage for a needed table is unknown, the client warns and keeps the existing
selection. It does not infer missing records from days without sales. For
confirmed coverage, calendar month steps use the actual month lengths,
including leap years. Unknown coverage keeps the previous sampling schedule.
Neither mode changes the windows specified by the query.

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
