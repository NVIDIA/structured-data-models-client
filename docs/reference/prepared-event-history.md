<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prepare event history

The [preparation examples](../../examples/local/prepared_event_history.py)
operate on small pandas tables before schema creation. Save the prepared data
and use the same keys on every read. For large tables, perform these joins in
the source and preserve the same rules.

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
