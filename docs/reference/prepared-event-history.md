<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prepare event history

The [preparation examples](../../examples/local/prepared_event_history.py)
operate on small pandas tables before schema creation. Run the examples on
this page from the repository root. Save the prepared data
and use the same keys on every read. For large tables, perform these joins in
the source and preserve the same rules.

For lifetime totals, prepared reports, prior model scores and changing status,
see [Prepare historical features](prepared-features.md).

## Check coverage before counting a day of sales

`RecentOrders` is empty. `CurrentOrders` is a view of last year's inventory.
`OrdersArchive` contains the sales. Check the contents before choosing by name.

Start with catalog statistics for the **same snapshot, filters and date
column**. An existing SDK schema supplies column names without another read.
You can also reuse `EventSources.summary.to_dict('index')` from the next
example. Use `rows` for exact counts and `estimated_rows` for estimates.

```python
import pandas as pd
from examples.local.prepared_event_coverage import (
    calendar_day_end, checked_history, review_event_tables,
)

catalog = {
    table.name: {'columns': [c.name for c in table.columns]}
    for table in schema.metadata_report().tables
}
zone = 'America/Los_Angeles'
catalog['OrdersArchive'].update(
    kind='table', origin='All stores', rows=5000,
    first=pd.Timestamp('2024-01-01', tz=zone),
    last=pd.Timestamp('2024-03-02', tz=zone),
)
catalog['CurrentOrders'].update(
    kind='view', origin='Inventory', estimated_rows=500,
    last=pd.Timestamp('2023-12-31', tz='UTC'),
)
start = pd.Timestamp('2024-03-01', tz=zone)
end = start + pd.DateOffset(days=1)
print(review_event_tables(
    catalog, date='Sold', required=['Buyer', 'Amount'], since=start,
    frames={'RecentOrders': recent}, max_rows=1000,
).to_string())
```

The [review helper](../../examples/local/prepared_event_coverage.py) makes
no remote calls. Pass only complete, already loaded frames. It checks the date
column only when bounds are missing and the whole column fits the remaining
row budget, zero by default. Use comparable timestamps for bounds and
`since`. Unknown dates appear as `NaT`. A partial sample cannot prove a
table is empty or establish its bounds.

Ask the data owner which table and filters cover the requested customers.
Keep an empty structure if needed for its schema. Keep older sources needed
for training. Equal counts or a recent sale cannot confirm completeness.
Use a distinct name for each snapshot or filtered view and confirm its
recorded intervals independently, including any gaps.

```python
from sdm_client import PredictiveQuery, Relationship, Schema

# The data owner confirmed this interval for all stores.
history_start = pd.Timestamp('2024-01-01', tz=zone)
recording = {'OrdersArchive': [(history_start, end)]}
catalog['Customers'] = {'rows': len(customers)}
with checked_history(
    'March 1 spending', catalog=catalog, entities=['Customers'],
    required={'OrdersArchive': (history_start, end)}, confirmed=recording,
    excluded=['Profiles'],
):
    sales = archive[['OrderID', 'Buyer', 'Amount']].copy()
    sales['Closed'] = calendar_day_end(archive.Sold, zone=zone)
    daily = Schema.from_data(
        {'Customers': customers[['ID']], 'OrdersArchive': sales},
        primary_keys={'Customers': 'ID', 'OrdersArchive': 'OrderID'},
        relationships=[Relationship('OrdersArchive', 'Buyer', 'Customers', 'ID')],
        time_columns={'OrdersArchive': 'Closed'},
    )
    query = PredictiveQuery(
        'PREDICT SUM(OrdersArchive.Amount, 0, 1, days) FOR EACH Customers.ID', daily
    )
    answers = query.labels(10, anchor_time=start.tz_localize(None))
```

### Missing orders or zero purchases?

Orders on February 29 and March 2 leave March 1 in doubt. Did nobody
buy anything, or did the feed fail? Without a coverage check, `labels()`
can give $0 in either case.

| Evidence for March 1 | What happens |
| --- | --- |
| A load failed or coverage is unknown | Stop before reading orders. The missing period could hide purchases. |
| The required table is absent or unexpectedly empty | Name the table and the spending calculation that cannot proceed. |
| A source fails during a read | Preserve the SDK error code, details and cause. Discard the failed result. |
| The feed is complete and a customer made no purchases | Accept $0 for that customer. |
| Optional Profiles is unavailable | Continue without loading it. |

Use the catalog for the selected snapshot. Supply exact counts only when
already available. An estimate of zero is inconclusive. List linked tables
left out of this calculation in `excluded`. The example offers to look
elsewhere and leaves that decision to the caller.

Check the entire period used by the task, including earlier training examples
and any tables used in conditions. Each interval includes its start and
excludes its end. Keep gaps separate. For example, a load that stopped on
March 1 and resumed on March 2 covers `(history_start, start)` and
`(end, next_stop)`. Neither includes March 1. Get this information from
recording logs or the data owner for the same customers and filters.
An incorrect declaration of complete coverage can still produce a false zero.

For automatic training examples, also pass
[confirmed recording periods](date-rules.md#complete-historical-examples)
through `data_coverage` on the time axis of the query. When using calendar
labels as above, check the original reporting dates before relabeling.

PQL excludes the start and includes the end. With raw timestamps, a local
February 29 midnight anchor includes $75 that afternoon and $20 at midnight on March 1.
It misses $30 later on March 1. For whole days, label each sale with the
**next calendar date**. With a March 1 anchor, both March 1 sales now have
the March 2 label and give **$50**.

Localize timestamps in their original zone first. The example converts to
the reporting zone before assigning dates, even on 23- and 25-hour days.
For dates without times, pass parsed midnight dates with `zone=None`.
Use the same calendar labels for all dates in the daily graph. Keep the
original timestamps for elapsed-time windows and publication checks.
This example assumes sales are known by day close. For late corrections,
[check each cutoff separately](#keep-corrections-out-of-earlier-examples).

## Choose one copy of each event

Compare sources before assigning new row IDs. If order 7 was corrected
from $100 to $80, loading both versions adds $180 for one purchase.
Matching totals can also hide a change of customer.

Use the [event source example](../../examples/local/prepared_event_sources.py)
with snapshots covering the same task and reporting period. Supply the
object type, source tables and any known filters or joins from your catalog.
The example leaves missing source information unknown.

```python
from examples.local.prepared_event_sources import EventSources

review = EventSources(
    {'jan': january, 'raw': raw_february, 'clean': clean_february, 'view': filtered},
    key=['OrderID'], customer='Buyer', date='Day', amount='Amount',
    origins={
        'jan': ('external table', 'January export'),
        'raw': ('table', 'February orders'),
        'clean': ('table', 'February orders after corrections'),
        'view': ('view', 'clean filtered to buyer C1'),
    },
)
print(review.summary.to_string())
shared, changes = review.compare('raw', 'clean')
print(len(shared), changes.head())
```

Use a stable key such as `['StoreID', 'OrderID']` if order numbers repeat
across stores. A composite customer ID can use `customer=['StoreID', 'Buyer']`.
Keep fields that may change, such as the buyer on a corrected order, out of
the event key. Align column types, units and time zones first. Each source
must contain at most one visible row per key. Only shared keys need a
comparison of buyer, date and amount. A correction can change any of them.

After confirming the correction, keep January and clean February. A complete
combined table would work on its own. Exclude the raw copy because it repeats
orders and the view because it omits other customers.

```python
orders = review.select(priority=['jan', 'clean'])
```

List sources in confirmed order of preference. The first source wins for
shared keys. Later sources fill gaps. Selection fails if an event from an
omitted source would disappear. Rows absent from every source require an
independent record of expected IDs to detect.

Reuse the resulting table for the same cutoff. For historical corrections,
pass `known_at='PublishedAt'` and `as_of=pd.Timestamp('2024-03-01')` to
`EventSources` to exclude versions published later. The sale date still
defines the sales window. Use a separate snapshot for earlier cutoffs.
If publication history is unavailable, ask for it before backtesting.

## Keep corrections out of earlier examples

An order sold March 1 was recorded as $100. Corrections on March 5 and
March 10 changed it to $120 and then $90. Another $30 order exists only
in the archive. These are the histories for the same customer.

| Example date | First order | Archive order | Total |
| --- | ---: | ---: | ---: |
| March 3 | $100 | $30 | $130 |
| March 7 | $120 | $30 | $150 |
| March 11 | $90 | $30 | $120 |

A March 11 snapshot still says the sale happened March 1. Filtering it
by sale date would put $90 in the March 3 training example. Use a separate
history for every customer and date, including each training date.

First confirm the snapshots describe the same events. Check keys, columns,
counts, reporting periods and overlapping IDs as above. For an archive
with multiple rows per order, compare copies by order ID and publication
time. Agree whether the report needs current amounts or historical amounts.
For a current report, use the latest confirmed cutoff. For backtesting,
use the original cutoffs.

Give each example a unique `ExampleID`. Supply the customer key, `AsOf`
and a boolean `Complete` for each row in `cutoffs`. Confirm coverage from
the source before marking it complete. Missing revisions cannot be inferred.
Use parsed timestamps with a time zone or in UTC. A correction published
exactly at the cutoff is included. Identical copies count once. Conflicting
values for one key and publication time stop preparation.

```python
from examples.local.prepared_event_sources import events_by_cutoff
from sdm_client import RelationalTask, Relationship, Schema

history = events_by_cutoff(
    {'archive': archive, 'current': current}, cutoffs,
    key=['Store', 'OrderID'], customer=['Store', 'Buyer'],
    date='Sold', known_at='Published', amount='Amount',
)
orders = history[['ExampleID', 'Store', 'OrderID', 'Sold', 'Amount']]
schema = Schema.from_data(
    {'Examples': cutoffs[['ExampleID']], 'Orders': orders},
    primary_keys={
        'Examples': 'ExampleID',
        'Orders': ('ExampleID', 'Store', 'OrderID'),
    },
    time_columns={'Orders': 'Sold'},
    relationships=[Relationship('Orders', 'ExampleID', 'Examples', 'ExampleID')],
)
```

Use the same example IDs and dates for the request. Here `training` has
`ENTITY` and `TARGET`, and `scoring` has only `ENTITY`. Each `ENTITY` must match
the single-column key of the example table. Related tables can use composite
keys. If a scoring ID or category can exceed the signed 64-bit range, supply
the entire column as text on both sides of the link. This keeps the same
representation across batches. If a foreign key component serves only to
identify rows, you can instead set its semantic type to `ID` before sampling.

Some sources, including Snowflake, return fractional decimals as floating
point numbers. Distinct IDs can then compare equal. For exact decimal IDs,
cast both sides of the link to text with the same format in the source
before building the schema. Changing the semantic type cannot restore
digits lost during a read.

Supply only [completed training answers](prepared-targets.md#keep-future-answers-out-of-training)
known by the scoring date. Group requests by scoring date when the set of
available answers changes.

```python
anchors = cutoffs.set_index('ExampleID').AsOf
request = schema.materialize_examples(
    RelationalTask('regression', 'Examples'),
    training.assign(ANCHOR_TIMESTAMP=anchors.loc[training.ENTITY].array),
    scoring.assign(ANCHOR_TIMESTAMP=anchors.loc[scoring.ENTITY].array),
)
```

`Store` and `OrderID` identify the purchase. Adding `ExampleID` keeps its
versions separate across cutoffs. Link each row to its example through
`ExampleID`. Joining through the customer could expose a later correction.
Keep publication dates in `history` for auditing.

For a PQL sales total, use only the rows for the selected cutoff with the
original sale date. Summing across examples counts the same order more than
once.

Prepare all requested dates together. The helper sorts versions once and
finds matching cutoffs by customer. Reuse the output for the same inputs.
For large histories, run the equivalent join in the source. Each version
starts when both sale and publication have occurred. It ends just before
the next publication for the same event, even if the buyer changes.

## Count only the spending known at each cutoff

On March 1 a customer placed a $10 order, a $10 test order, a €10 order
and a 1,000 cent order. The last order was deleted on March 4. We learned
about the deletion on March 6. Excluding tests and using $1.10 per euro
gives $31 on March 3 and 5, then $21 on March 7. Using the March 7 snapshot
for training would understate March 3 spending by $10.

Keep each order revision with its original `Amount`, `Currency`, `Unit`,
`Sold`, `Published` and boolean `IsTest`. A changed test flag needs its own
publication time. Supply `DeletedAt` and `DeletionKnownAt` together, or leave
both missing when there is no deletion. With `include_deleted=False`, an order
stops counting when both dates have arrived. Use one row per buyer and
cutoff with `ExampleID`, `Buyer`, `AsOf` and `Complete` as above.

Agree on a rate source and a `RateDate` for each order. This example uses
the sale day. Each quote gives the number of **US cents per input unit**.
Even the dollar and cent rules are explicit. Use parsed timestamps for
all dates and integers or exact decimals for amounts.

```python
from decimal import Decimal, ROUND_HALF_EVEN
import pandas as pd
from examples.local.prepared_event_sources import spending_by_cutoff

day = pd.Timestamp('2024-03-01')
rates = pd.DataFrame({
    'Currency': ['USD', 'EUR', 'USD'],
    'Unit': ['dollar', 'euro', 'cent'],
    'RateDate': day, 'Published': day,
    'TargetCurrency': 'USD', 'TargetUnit': 'cent',
    'Rate': [Decimal('100'), Decimal('110'), Decimal('1')],
})
orders, counts = spending_by_cutoff(
    {'orders': revisions}, cutoffs, rates,
    key=['Order'], customer='Buyer',
    include_tests=False, include_deleted=False,
    target_currency='USD', target_unit='cent', rounding=ROUND_HALF_EVEN,
)
```

The helper uses the latest matching quote published by each cutoff. Missing
or conflicting quotes stop preparation. Choose half-even or half-up rounding
once per order. In this example `ConvertedAmount` holds signed integer cents.
Sum cents before formatting a total in dollars. Keep the originals for
auditing. For exact accounting totals, sum with Python integers before
sending data to the model.

Review `counts` by example ID. Test and deletion counts can overlap.
Only `orders` goes into the graph, keyed by `(ExampleID, Order)` and linked
to its example as above. Reuse the prepared rows for the same inputs.

## Keep sale IDs stable

Two purchases by the same customer need different sale IDs, even when all
their other values match. Use an existing sale ID when available. Otherwise,
assign IDs once to a fixed copy:

```python
sales = fixed_snapshot_ids(sales, key='SaleKey')
sales.to_parquet('sales_snapshot.parquet', index=False)
```

Read this saved copy on subsequent calls. Running the assignment again after
sorting or appending rows would change what the IDs mean.

Country totals are a different query:

```text
PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.Country
```

With a Sales-to-Customers relationship, the SDK creates one internal entity
per distinct, non-missing country. All linked sales contribute, including
repeated purchases. Customers without a country do not belong to a country
entity, and the SDK warns about the missing values. The rules for a prediction
per value of a column are in
[Writing a query across tables](queries.md#one-prediction-per-value-of-a-column).

## Net sales after refunds

A customer paid $100 on April 5. Refunds of $20 on April 10 and $10 on May 3
give $80 in the first 30 days after April 1 and −$10 in the next 30 days.
This example counts each refund when issued. Confirm which date to use,
the currency and the unit with the reporting team first.

| Input | Required columns |
| --- | --- |
| Customers | `CustomerKey` |
| Sales | `SaleID`, `CustomerKey`, `Day`, `Amount`, `Currency`, `Unit` |
| Refunds | `RefundID`, `SaleID`, the selected refund date, `Amount`, `Currency`, `Unit` |

Use stable IDs that are unique across sales and refunds. Several refunds can
reference one sale. Each needs its own ID. Supply nonnegative amounts on
both sides. Convert currencies and units upstream if needed. Integer minor
units such as cents keep the prepared table exact. `SUM` answers are float32,
so a total beyond 16,777,216 units ($167,772.16 in cents) can be rounded. Use
parsed dates known at the time of each event. Times without a zone mean UTC.

```python
import pandas as pd
from examples.local.prepared_event_history import net_sales_events
from sdm_client import PredictiveQuery, Relationship, Schema

events = net_sales_events(
    customers, sales, refunds,
    refund_date='IssuedAt', currency='USD', unit='dollars',
)
schema = Schema.from_data(
    {'Customers': customers[['CustomerKey']], 'Events': events},
    primary_keys={'Customers': 'CustomerKey', 'Events': 'EventID'},
    relationships=[Relationship('Events', 'CustomerKey', 'Customers', 'CustomerKey')],
    time_columns={'Events': 'Day'},
)
query = PredictiveQuery(
    'PREDICT SUM(Events.Amount, 0, 30, days) FOR EACH Customers.CustomerKey',
    schema,
)
answers = query.labels(10, anchor_time=pd.Timestamp('2024-04-01'))
```

Prepare Events once and reuse it. The helper matches each refund to its sale,
uses that sale's customer and stores the refund as a negative amount. Keep the
original sales and refunds outside this schema so each event appears once.
The query excludes April 1 and includes May 1.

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

Each total is dated at its cutoff, midnight UTC on the first day of the
following month. Confirm with the reporting team that this cutoff suits the
data. The helper supports no other schedule. Both input tables have one row
per `CustomerKey` and the same monthly columns. Supply numeric totals in one
unit and parsed publication timestamps in `published`. Times without a zone
mean UTC. Use a missing timestamp when availability is unknown.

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

Reuse the prepared table. Each `SaleID` combines the customer and the cutoff,
so it keeps its meaning when customers or months are added. March's $30
missed April 1, so its amount stays blank. The helper warns with the number
of totals it blanked in each month. April's window excludes April 1
and includes May 1. With one total per customer per month, `LAST` skips a
missing answer and keeps a recorded zero. `SUM` would turn both into zero.
Keep the original columns and publication times out of the model inputs.

The [monthly forecast chart](date-rules.md#show-historical-totals-beside-a-monthly-forecast)
labels a month with its own first day instead. April's total has the cutoff
May 1 here and the label April 1 there.

## Use the region recorded at purchase

Current store regions remain valid for grouping by today's regions. For
historical regions, keep the region saved on each sale or join recorded history:

```python
sales = region_at_sale(sales, store_history)
```

History contains `StoreKey`, `Region`, `ValidFrom` and `ValidTo`. Each interval
includes its start and excludes its end. Both dates must be present, and a
store's intervals must not overlap. A sale exactly when the store moves from
West to East belongs to East. Missing history remains unknown.

Use `FOR EACH Sales.RegionAtSale` to group by the recorded value. A region
must already be known at the prediction date to be a prediction entity. A
static Regions table can provide the complete known region list, linked from
`Sales.RegionAtSale`, when that is the intended entity set. The SDK cannot
recover an old region from an overwritten current value.

## Choose the shipment date

Declare both dates of a sale, the order date first:
`time_columns={'Sales': ['OrderDate', 'ShipDate']}`. The first date says when
a sale is known. The ship date is blank on a sale while it is after the
example's anchor, so an order placed before the prediction date is an input
while its future shipment stays hidden.

A window over Sales then names its date with `ON`. This counts shipments:

```python
query = PredictiveQuery(
    'PREDICT COUNT(Sales.*, 0, 30, days ON Sales.ShipDate) '
    'FOR EACH Customers.CustomerKey',
    schema,
)
```

`ON Sales.OrderDate` counts orders placed instead. A missing shipment date
cannot contribute to a dated shipment count. Windows `(0, 30, days)` exclude
the prediction date and include day 30.

## Expand lists without losing positions

```python
list_snapshots, items = expand_item_lists(orders, availability_column='ObservedAt')
orders = orders.drop(columns=['ProductKeys', 'ObservedAt'])
```

An order's `[5, missing, 5, 7]` becomes four Items rows at positions 0–3. Each
row has the stable composite key `(OrderKey, Position)`. Link `Items.OrderKey`
to Orders and `Items.ProductKey` to Products. The missing product stays missing
and the two occurrences of product 5 remain separate items. Use a common, exact
ID type across the lists and Products. The helper refuses a numeric mixture
that would round a product ID.

The list snapshot retains `ItemsKnown` and `ItemCount`. An empty list has count 0.
An unknown list has a missing count. Keep those flags when interpreting an
item-row count, since either kind has no item rows. An entirely empty Items
table is preparation output, not a usable relational input table.

Add the snapshots as an ItemLists table, keyed by `OrderKey` and linked to
Orders. Set both ItemLists and Items clocks to `AvailableAt`. Use the actual
order creation date for the Orders clock. Before a list was observed, its
order can be visible while its count, status and items remain hidden. Do not
copy the later list metadata onto the earlier order row.

The example assumes the saved list and its positions
describe a fixed snapshot. Changing lists need their own item identities and
recorded availability history.

## Decide whether to keep a lookup

To predict sales by category, keep the path from Sales through Products
to Categories. A separate Brands table may repeat the code and name on
Products. Even then, removing that link can change which neighbors the model
sees. Keep all tables by default.

The [lookup example](../../examples/local/prepared_lookups.py) checks one
fixed snapshot. Supply the complete keys and relationships, and list every
table the task requires. This example compares a candidate with the original
graph. Only propose an omission after confirming what the lookup means.

```python
import pandas as pd
from examples.local.prepared_lookups import LookupSelection
from sdm_client import PredictiveQuery, Relationship, Schema

choice = LookupSelection(
    tables,
    primary_keys={'Sales': 'ID', 'Products': 'ID', 'Categories': 'ID', 'Brands': 'Code'},
    relationships=[
        Relationship('Sales', 'ProductID', 'Products', 'ID'),
        Relationship('Products', 'CategoryID', 'Categories', 'ID'),
        Relationship('Products', 'BrandCode', 'Brands', 'Code'),
    ],
    required=['Sales', 'Products', 'Categories'],
    omit={'Brands': ('BrandName', 'Name')},
)
print(choice.omitted)
schema = Schema.from_data(choice.tables, **choice.graph, time_columns={'Sales': 'Sold'})
choice.apply_categories(schema)
```

The helper checks links and columns first. It compares each distinct
`Products.BrandCode` and `Products.BrandName` pair with `Brands.Code` and
`Brands.Name`. Two products can share a brand. Two names for the same code,
a duplicate lookup key, a missing value or an unmatched code stop preparation.
Use aligned integer or text types. Keep codes such as `01` as text.

Only a static, single-link lookup with just a code and a name can be
omitted here. Keep extra fields such as region, shared relationships and
time-dependent mappings for separate review. Reuse the selection for the
same data and task. For large remote tables, compare projected pairs at the
source and check for duplicate lookup keys before deduplicating anything.

```python
query = PredictiveQuery(
    'PREDICT SUM(Sales.Amount, 0, 1, days) FOR EACH Categories.ID', schema
)
request = query.materialize(
    indices=[2, 1], anchor_time=pd.Timestamp('2024-03-01'),
    context_anchor_time=pd.Timestamp('2024-02-29'), num_context_samples=2,
    num_neighbors=[12, 12], random_seed=42,
    data_coverage={'Sales': [['2024-02-27', '2024-03-03']]},
)
choice.check_request(request)
```

For date-only sales, $20 and $30 of shoes give category 1 a $50 label.
A $10 bag gives category 2 a $10 label. The scoring order stays 2 then 1.
Both the brand code and name remain categorical features.

The check inspects every materialized batch. If the deployment specifies
a table limit, pass it as `max_tables`. The check counts declared related
tables, including generated ones, and counts the instance table when it
is an entity. This can overestimate the number reachable at the endpoint.
Exceeding the limit stops the check without dropping tables.

Repeat with `omit={}` on the same historical cutoffs. Match the scoring
IDs, labels, sampling settings and model. Compare predictions with held-out
sales for each group. Equal labels alone cannot establish equal accuracy.
Keep the original graph if the change hurts a group that matters.
