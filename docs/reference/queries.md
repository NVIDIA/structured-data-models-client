<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Writing a query across tables

A query names a column as `table.column`.
When the column is on another table, the query reaches it through the links.
This page gives the rules for that.

The examples use one small shop.
Customers buy in stores, and some sales are returned.
Customers and stores each belong to a region.

```python
import pandas as pd
from sdm_client import PredictiveQuery, Relationship, Schema

tables = {
    'Regions': pd.DataFrame({'RegionKey': [1, 2], 'Name': ['West', 'East']}),
    'Customers': pd.DataFrame(
        {'CustomerKey': range(6), 'RegionKey': [1, 2] * 3, 'Segment': list('ababab')}
    ),
    'Stores': pd.DataFrame({'StoreKey': range(3), 'RegionKey': [1, 2, 1]}),
    'Sales': pd.DataFrame(
        {
            'SaleKey': range(120),
            'CustomerKey': [i % 6 for i in range(120)],
            'StoreKey': [i % 3 for i in range(120)],
            'Amount': [10.0 + i % 7 for i in range(120)],
            'Channel': ['web', 'store', 'app'] * 40,
            'SaleDate': pd.date_range('2024-01-01', periods=120, freq='D'),
            'ShipDate': pd.date_range('2024-01-03', periods=120, freq='D'),
        }
    ),
    'Returns': pd.DataFrame(
        {
            'ReturnKey': range(20),
            'SaleKey': range(0, 120, 6),
            'ReturnDate': pd.date_range('2024-01-05', periods=20, freq='6D'),
        }
    ),
}
keys = {
    'Regions': 'RegionKey',
    'Customers': 'CustomerKey',
    'Stores': 'StoreKey',
    'Sales': 'SaleKey',
    'Returns': 'ReturnKey',
}
links = [
    Relationship('Customers', 'RegionKey', 'Regions', 'RegionKey'),
    Relationship('Stores', 'RegionKey', 'Regions', 'RegionKey'),
    Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
    Relationship('Sales', 'StoreKey', 'Stores', 'StoreKey'),
    Relationship('Returns', 'SaleKey', 'Sales', 'SaleKey'),
]
schema = Schema.from_data(
    tables,
    primary_keys=keys,
    time_columns={'Sales': 'SaleDate', 'Returns': 'ReturnDate'},
    relationships=links,
)
```

## Inspect a query before choosing IDs

Use `validate()` to check relational PQL against an existing schema.
It reads no rows and makes no model calls.

```python
query = PredictiveQuery(
    "PREDICT SUM(Sales.Amount WHERE Sales.Channel = 'web', 0, 30, days) "
    "FOR EACH (Sales.CustomerKey -> Customers.CustomerKey -> Customers.Segment, Sales.StoreKey)",
    schema,
)
result = query.validate()
if result.valid:
    print([(c.table, c.name) for c in result.entity.columns])
    print(result.target.operation, result.target.column.name)
else:
    print(result.errors)
```

Here the ID is a pair, such as `('a', 1)`. Each column gives its own table and name.
Groups follow the order in the query. A composite primary key follows the order in the schema.
Use that order both for scoring IDs and for matching results back to rows.

The operation is `SUM` and the input is `Sales.Amount`.
The window starts at 0 and ends at 30 days.
The filter on web sales is `result.target.condition`.
A filter after `FOR EACH` is `result.entity.condition`.

For `COUNT(Sales.*, 0, 30, days) > 0`, the target operation is `>`.
Its two `arguments` are the count and the integer zero.
Logical operators and lists also keep their arguments in order.
A literal's operation gives its type and its value is text to preserve numeric precision.
A direct field uses the operation `COLUMN`.
Operations reflect how the validator interprets the query. For example,
`LIKE 'F%'` becomes `STARTS WITH` and the literal `F`.

| What to inspect | Where to look |
| --- | --- |
| Explicit IDs in `FOR ... IN (...)` | `result.entity.ids` holds the predicate |
| Date used by an aggregation, including `ON` | `time_column` on that expression |
| Unbounded history | `window.start` is `None` |
| `ASSUMING` condition | `result.assuming` |
| Forecast steps | `result.forecast_steps` is 1 for a single prediction |
| `RANK TOP` limit | `result.top_k` holds the digits as text |
| Explicit paths to the same column | `result.resolved_text` shows the paths. A column alone identifies only its table and name. |

Omitted optional clauses have value `None`. A rejected query has errors and no query details.
Warnings use Python's warnings system. Technical failures raise exceptions.
This check uses the relational model's rules. At materialization time the selected model's rules apply.
Validation cannot check whether the requested IDs exist, whether enough history is available,
or whether the endpoint will accept the prediction.

## Paths

A path is the list of columns a query follows, joined by `->`.
Each step either crosses a link, from one end to the other, or moves to another column of the same table.
This path reads the region of the store a sale was made in:

```text
Sales.StoreKey -> Stores.StoreKey -> Stores.RegionKey -> Regions.RegionKey -> Regions.Name
```

A path stands where its last column would: in the target, in a filter, or in an aggregation.
Here it keeps only the sales made in western stores:

```python
request = PredictiveQuery(
    "PREDICT SUM(Sales.Amount WHERE Sales.StoreKey -> Stores.StoreKey -> "
    "Stores.RegionKey -> Regions.RegionKey -> Regions.Name = 'West', 0, 30, days) "
    'FOR EACH Customers.CustomerKey',
    schema,
).materialize(indices=[1, 2])
```

**Leave the path out when only one route can be followed.**
`PREDICT Customers.Segment FOR EACH Sales.SaleKey` follows `Sales.CustomerKey`, the one link from sales to customers.
It asks the same as `PREDICT Sales.CustomerKey -> Customers.CustomerKey -> Customers.Segment FOR EACH Sales.SaleKey`.

**Write the path when several routes can be followed.**
A sale reaches a region through its customer and through its store.
So `PREDICT Regions.Name FOR EACH Sales.SaleKey` is refused, and the message lists a path for each route:

```text
No foreign key of table Sales points at table Regions's key, so the query must write the path it follows. Write one of these in place of 'Regions.Name': 'Sales.CustomerKey -> Customers.CustomerKey -> Customers.RegionKey -> Regions.RegionKey -> Regions.Name', 'Sales.StoreKey -> Stores.StoreKey -> Stores.RegionKey -> Regions.RegionKey -> Regions.Name'.
```

Two links between the same two tables are two routes as well.
If each sale named a buyer and a seller, a count of a customer's sales would write `Sales.BuyerKey -> Sales.*` or `Sales.SellerKey -> Sales.*`.

An aggregation's path starts at the column that links to the entity.
So a route that leaves the entity's own row by a link up cannot be written: with cards and transactions that each name a customer, a sum of transactions for each card is refused.
This totals each region's sales through its stores:

```text
PREDICT SUM(Stores.RegionKey -> Stores.StoreKey -> Sales.StoreKey -> Sales.Amount, 0, 30, days) FOR EACH Regions.RegionKey
```

A column read for one row must be one value, so each step of its path must reach one row, as a step up a link does.
A column that many rows hold is refused, and the message shows what to write instead: an aggregation in the target, and a count in a filter, such as `COUNT(Returns.* WHERE Returns.ReturnDate > 2024-02-01, 0, 30, days) > 0`.
Routes are searched within six links.
A step that is no link of the schema is refused at that step.

## The date a window counts by

A window, such as `0, 30, days`, counts rows by a date.
A table with one date needs nothing more.
`ON`, written after the window's unit, names the date where there is a choice.

A table can have several dates.
`time_columns` takes them as a list, and the first says when a row is known:

```python
dated = Schema.from_data(
    tables,
    primary_keys=keys,
    time_columns={'Sales': ['SaleDate', 'ShipDate'], 'Returns': 'ReturnDate'},
    relationships=links,
)
request = PredictiveQuery(
    'PREDICT COUNT(Sales.*, 0, 30, days ON Sales.ShipDate) '
    'FOR EACH Customers.CustomerKey',
    dated,
).materialize(indices=[1, 2])
```

This counts each customer's sales shipped in the next 30 days.
A later date is blank on a row while it is after the example's anchor, so the model never sees a ship date before it happens.
Every window over a table of several dates names one.
Without `ON` the query is refused, and the message lists the dates.
`schema['Sales'].later_time_columns` lists the dates after the first.
In Java, declare them with `FromSourceOptions.builder().timeColumns("Sales", "SaleDate", "ShipDate")` or `schema.withTimeColumns("Sales", "SaleDate", "ShipDate")`, and read them back with `Table.laterTimeColumns()`.

A table with no date of its own counts by a date of a table it links to, or of a table on the route.
`ON` names that date, and can carry the path to it, as a column can.
Here orders are dated by the day each order names:

```python
days = pd.DataFrame(
    {
        'DateKey': [int(d.strftime('%Y%m%d')) for d in pd.date_range('2024-01-01', periods=150)],
        'Date': pd.date_range('2024-01-01', periods=150),
    }
)
orders = pd.DataFrame(
    {
        'OrderKey': range(120),
        'CustomerKey': [i % 6 for i in range(120)],
        'OrderDateKey': [int(d.strftime('%Y%m%d')) for d in pd.date_range('2024-01-01', periods=120)],
        'Amount': [10.0 + i % 7 for i in range(120)],
    }
)
keyed = Schema.from_data(
    {'Customers': tables['Customers'][['CustomerKey']], 'Orders': orders, 'Days': days},
    primary_keys={'Customers': 'CustomerKey', 'Orders': 'OrderKey', 'Days': 'DateKey'},
    time_columns={'Orders': None, 'Days': 'Date'},
    relationships=[
        Relationship('Orders', 'CustomerKey', 'Customers', 'CustomerKey'),
        Relationship('Orders', 'OrderDateKey', 'Days', 'DateKey'),
    ],
)
request = PredictiveQuery(
    'PREDICT SUM(Orders.Amount, 0, 30, days ON Orders.OrderDateKey -> Days.DateKey -> Days.Date) '
    'FOR EACH Customers.CustomerKey',
    keyed,
).materialize(indices=[1, 2])
```

The rows of `Days`, a date lookup table, are not counted as events: the table is only read for each order's date.
With one route to the date's table, `ON Days.Date` is enough; the path is needed only where several routes reach that table.
Without `ON`, the query is refused, and the message suggests the date to name.

`ON` works in every clause with a window: the target, the entity filter, an aggregation inside a filter, and `ASSUMING`.
A table with a date of its own counts by its own dates; `ON` naming another table's date for it is refused.
[Date rules](date-rules.md) say how dates are read.

## One prediction per value of a column

`FOR EACH` a key predicts once per row.
`FOR EACH` a column that is not a key predicts once per value of that column.
Here the entities are the sales channels:

```python
request = PredictiveQuery(
    'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Sales.Channel', schema
).materialize(indices=['web', 'app'])
```

`indices` names the values to predict for.
Each value stands for the rows that hold it, and the window counts those rows.

- The column's semantic type must be ID, categorical or timestamp. A number is refused; declare its semantic type where its values name groups.
- The target must be an aggregation, because many rows hold each value. `PREDICT Customers.Segment FOR EACH Sales.Channel` is refused.
- A column declared unique is refused, since each value is one row. Use the table's key instead.
- A value in `indices` that no row holds is refused.
- Rows with no value belong to no group, and a warning counts them.
- The column is read as it is now, so a row whose value changed counts toward its new value at every past date. A warning says so.

`WHERE` after `FOR EACH` takes conditions on the value itself.
`FOR EACH Sales.Channel WHERE Sales.Channel != 'app'` chooses the channels the model learns from, as an entity filter does for a key.

A condition on another column of the value's table is refused, because many rows hold each value.
`FOR EACH Sales.Channel WHERE Sales.Amount > 12` is refused with:

```text
The entity filter condition 'Sales.Amount > 12' references event column 'Sales.Amount' directly. Table 'Sales' can contain multiple rows for each 'values of Sales.Channel', so there is no single value to compare for each entity. Move this condition inside an aggregation. To select entities that have matching events, use 'COUNT(Sales.* WHERE Sales.Amount > 12, -INF, 0) > 0'.
```

The two ways to write it ask different questions:

- `FOR EACH Sales.Channel WHERE COUNT(Sales.* WHERE Sales.Amount > 12, -INF, 0) > 0` chooses which channels the model learns from: those with a sale above 12 by the example's date. Each label still sums all of a channel's sales.
- `PREDICT SUM(Sales.Amount WHERE Sales.Amount > 12, 0, 30, days) FOR EACH Sales.Channel` changes what is summed: only the sales above 12, for every channel.

Before anything is sent, the client states how many groups the request predicts for and in how many model calls, as the warning `GROUP_CALLS`.
A request predicts for at most 10,000 groups, and is refused above that before any model call.
`materialize(..., max_groups=20_000)` raises the limit; in Java, `MaterializeOptions.builder().maxGroups(20_000)`.

The model reads each group's values as features.
The group's row carries each grouping value, of its column's own type, in a column named `__kumo_group_<column>`, and per-row explanations show it under that name.

### A date as the group

A date or timestamp column can be the group, on every source.
A date's group is its midnight timestamp, as in `indices=[pd.Timestamp('2023-01-01')]`.

### Several columns of one table

List the columns after `FOR EACH` to predict once per combination of a segment and a region that some customer holds.

```python
request = PredictiveQuery(
    'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.Segment, Customers.RegionKey', schema
).materialize(indices=[('a', 1), ('b', 2)])
```

The older spelling `FOR EACH Customers.(Segment, RegionKey)` gives the same groups and model inputs.
Use parentheses for a composite primary key, as in `FOR EACH Budget.(StoreKey, Month)`.

Name each combination as a tuple in query order. In Java, use an ordered list.
Results come back under the same tuples.
A row missing a part is in no group.
A combination that no row holds is refused, though each of its values is held.
A part may be a date or a timestamp.

### Groups across tables

The parts of a group can come from several tables.
Each part is a column reached from the summed table by its links.
This sums sales for each pair of a customer segment and a store's region:

```python
request = PredictiveQuery(
    'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH '
    'Sales.CustomerKey -> Customers.CustomerKey -> Customers.Segment, '
    'Sales.StoreKey -> Stores.StoreKey -> Stores.RegionKey',
    schema,
).materialize(indices=[('a', 1), ('b', 2)])
```

Each part's path starts at the summed table, and the parts are separated by commas.
Where one route reaches each part's table, the short spelling in parentheses is enough.
In a shop where each sale names one customer and one promotion, that is `FOR EACH (Customers.Gender, Promotions.PromotionKey)`.
A part's path may end at the key its last link leads to: `Sales.PromotionKey -> Promotions.PromotionKey` groups as `Promotions.PromotionKey` does.
In this shop, sales reach customers through their customer and through their store's region, so `FOR EACH (Customers.Segment, Stores.RegionKey)` is refused, and the message lists the paths to write.

- Each combination that at least one sale reaches is a group, and its ID is a tuple in the order the query writes the parts.
- A sale counts once in each group it reaches.
- A sale with no value on a part's path is in no group, and the run reports it as `UNLINKED_ROWS`.
- A sale that reaches no row of a link table on a part's path is in no group either, and the run reports it under `UNLINKED_ROWS` too, as in `sales.sale_id: 1 row matches no row of sale_promotions.sale_id. This row counts for no group.`
- A group is a past example only from its first sale on.
- The entity filter can test a part, as in `WHERE Customers.Segment = 'a'`, or count the group's own sales.
- The model is shown two hops more for such a group: from the group to its sales.
- A forecast, `ASSUMING` and `ON` a later date of the summed table work as for any entity.

Parts read through the same link table are paired row by row.
In a shop where a link table `sale_promotions` holds each promotion a sale had and the channel it came by, this groups the sales by promotion and channel:

```text
FOR EACH sales.sale_id -> sale_promotions.sale_id -> sale_promotions.promotion_id,
         sales.sale_id -> sale_promotions.sale_id -> sale_promotions.channel
```

A sale with the link rows `(1, web)` and `(2, app)` belongs to the groups `(1, web)` and `(2, app)`, not to `(1, app)` or `(2, web)`.
Parts from different tables combine every value with every value: a sale by a customer of gender `F` with promotions 1 and 2 belongs to `('F', 1)` and `('F', 2)`.

The parts follow the rules of one column: an ID, a category or a timestamp, and no column declared unique on the summed table.
[Limits](limits.md#groups-across-tables) says what this costs.

## MIN, MAX and the sum of a key

`MIN` and `MAX` take a number, so `MAX(Sales.Amount, 0, 30, days)` is a regression.
A category or an ID held as numbers counts as a number.
A text category, an ID held as text and a boolean are refused, in a filter as well as in the target; ask with `FIRST`, `LAST` or `COUNT` instead.
The `MIN` or `MAX` of a date is no target on its own.
Compared with a date, that `MIN` or `MAX` is a yes-or-no question:

```text
PREDICT MAX(Sales.SaleDate, 0, 30, days) > 2024-03-15 FOR EACH Customers.CustomerKey
```

`FIRST` and `LAST` take the value of the window's earliest and latest row.
Of rows at the same time, `FIRST` takes the least value and `LAST` the greatest, whatever order the rows arrive in.
Text is ordered by code point, so capitals come before small letters.
Numbers are ordered by value, and false comes before true.

`SUM` and `AVG` refuse an ID column, keys and foreign keys included.
A number that is one part of a key of several columns is summed, though it is an ID, unless it is also a foreign key of one column.
A key part held as text is refused.

## An aggregation inside another's filter

An aggregation can sit in the filter of another.
This totals each customer's sales in the next 30 days that have no return in that time:

```python
request = PredictiveQuery(
    'PREDICT SUM(Sales.Amount WHERE COUNT(Returns.*, 0, 30, days) = 0, 0, 30, days) '
    'FOR EACH Customers.CustomerKey',
    schema,
).materialize(indices=[1, 2])
```

The inner aggregation counts the rows linked to each outer row: here, each sale's returns.
Both windows are measured from the same anchor, not from the sale's date.

In the target, the inner window must cover the outer one, in the same unit.
It starts at or before the outer start, or at `-INF`, and ends at or after the outer end.
A window that does not cover it is refused, and the message gives one that does:

```text
'COUNT(Returns.*, 0, 10, days)' is in the filter of an aggregation whose window is (0, 30, days), so its own window must cover that one: start at or before 0 and end at or after 30. Its window ends at 10, before 30. Write 'COUNT(Returns.*, 0, 30, days)' instead.
```

A forecast moves the inner window with the outer one at each step.
In the entity filter, the inner window need not cover the outer one.
`ASSUMING` takes no aggregation inside another's filter.
Past examples are dated at least the `ASSUMING` window before the prediction date, so an assumption never reads a row after it.
`ASSUMING` beside `FORECAST n TIMEFRAMES` is refused before anything is read, since each step would be asked without the assumption; ask each step as a query of its own, with one window and the `ASSUMING` clause.
