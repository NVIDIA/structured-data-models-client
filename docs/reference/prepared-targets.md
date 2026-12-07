<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prepare numeric targets

Some targets need a data-preparation step before schema creation. The runnable
[examples](../../examples/local/prepared_targets.py) leave the SDK's numeric and
relationship rules unchanged.

For stable row IDs, historical regions, shipment dates, list expansion and
purchase prices, see [Prepare event history](prepared-event-history.md).

## Durations

Choose a unit and put it in the column name. Two hours becomes
`DurationSeconds = 7200`. For values already stored as timedeltas:

```python
events['DurationSeconds'] = duration_seconds(events['Duration'])
events = events.drop(columns=['Duration'])
```

Parse numeric input with its known unit, for example
`pd.to_timedelta(values, unit='ms')` for milliseconds. Do not infer a unit from
the values' size. Missing values remain missing, and negative or fractional
durations remain signed numbers. A calendar month has no fixed number of
seconds. Choose a reference date and a calendar rule before converting it.

## Totals for promotions

Match sales by product and by each promotion's dates. The example includes
both endpoints and credits a sale to every matching promotion if periods
overlap. For a promotion from 1 March through 7 March, a 5 March sale counts
and a 9 March sale does not. Choose different overlap or boundary rules
explicitly if the business requires them.

```python
promotions = promotion_totals(
    promotions, sales, observed_through=pd.Timestamp('2024-03-31')
)
```

`observed_through` must describe confirmed sales coverage. A completed
promotion with no sales has a total of zero. A period whose outcome is not
yet known, or whose matching sales contain missing amounts, has a missing
total. Missing or reversed dates fail with the column name. For large data,
perform the same product/date join and aggregation in the source.

Use `PREDICT Promotions.TotalSales FOR EACH Promotions.PromotionID` as a static
prediction. Select completed, known promotions with `context_indices`. Set
each promotion's time column to the date at which its prediction would have
been made, and use `anchor_time='entity'`. Inputs for each example must have
been available at that date. Future sales and the prepared target cannot be
model features. Product links alone do not restrict sales to promotion dates.

## Unsupported columns

Drop unused unsupported columns before `Schema.from_data`, for example
`data.drop(columns=['Attachment'])`. For a Source, declare only selected
columns in `SourceTable.columns` before constructing `Schema(..., source=...)`.
This prevents them from entering previews and subsequent row reads.
`exclude_cols_dict` excludes model features later and does not prevent the
initial schema read. Keep columns needed by keys, dates, relationships, targets
or filters. Removing one requires correcting the corresponding configuration
or query.
