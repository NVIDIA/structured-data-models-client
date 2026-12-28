<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prepare historical features

A store sold $50 in February and $30 on March 10. On March 1, the $50 was
history and the $30 was part of the answer. Putting today's $80 total on the
store row gives the model that answer during training.

Use the [pandas example](../../examples/local/prepared_features.py) from the
repository root before constructing the schema. It takes one row per `EntityId` and `AsOf` cutoff
and returns a dated History table plus a separate audit table. A cutoff
includes events and publications at that instant. Supply parsed timestamps
in UTC or with a time zone and use the same integer or text ID type throughout.

## Decide which data was available

| Input | Rule |
| --- | --- |
| Cutoffs | Set `Complete` to true only if the event history available for that entity and date covers its whole lifetime. Unknown coverage counts as incomplete. |
| Sales | Supply unique `id`, `EntityId`, `SoldAt`, `KnownAt` and integer `Amount` in one unit such as cents. Both dates must have passed. Complete history with no eligible sales gives zero. |
| Reports | When history is incomplete, use a documented `Source` with `Scope='lifetime'`, `Through <= KnownAt <= AsOf` and an `Amount`. Choose the latest covered period, then the latest revision available for it. `SpendThrough` shows how old the total is. |
| Statuses | For each entity, a status must end on or before the next one starts. Only the last status can have a blank `ValidTo`. A gap leaves the status unknown and keeps the store. |
| Scores | Omitted by default. For a task needing a previous prediction, pass `scores` and an explicit `score_model` version. Use only the latest eligible `Score` from that `Model`. |

A February sales report published March 3 repeats the sale. Keep the original
sale. Never add a report to its source events or use a monthly report as a
lifetime total. The helper warns when it excludes reports with no publication
date. Without either complete history or a suitable report, spend stays missing.

A status takes effect when both `ValidFrom` and `KnownAt` are reached.
The helper warns and skips rows missing either date. For each `ValidTo`,
record when you learned of the end in `ValidToKnownAt`. The status ends
as soon as both dates are reached. If a store closed March 10 but you
learned of it March 20, a March 15 prediction still sees it as open.
The audit hides the end date until March 20. For a scheduled closure
known from the start, use the original `KnownAt`.

Record the exact source snapshot and definition of each report. For a score,
record the actual input snapshot in `Inputs`. Both `TrainingCutoff` and
`InputsKnownAt` must be no later than publication in `KnownAt`. Set
`Independent=True` only after verifying that neither training nor scoring
used the answer being predicted. The helper checks these declarations. It
cannot establish data coverage or independence from column names.

## Build the schema once

This example uses stores with sales available when they happened. A single
Sales clock is unsafe for late arrivals. If sales arrive late, prepare the
features using both dates and keep late information out of the raw inputs.
Decide separately whether the target measures sales or postings.

```python
import pandas as pd
from examples.local.prepared_features import prepare_features
from sdm_client import PredictiveQuery, Relationship, Schema

history, audit = prepare_features(
    cutoffs, sales, reports=reports, statuses=statuses
)
if not sales.SoldAt.eq(sales.KnownAt).all():
    raise ValueError('This Sales table requires immediate publication.')

tables = {
    'Stores': stores[['id']],
    'Sales': sales[['id', 'EntityId', 'SoldAt', 'Amount']],
    'History': history,
}
schema = Schema.from_data(
    tables,
    primary_keys={name: 'id' for name in tables},
    time_columns={'Stores': None, 'Sales': 'SoldAt', 'History': 'AsOf'},
    relationships=[
        Relationship(name, 'EntityId', 'Stores', 'id')
        for name in ('Sales', 'History')
    ],
)
query = PredictiveQuery(
    'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Stores.id', schema
)
request = query.materialize(
    indices=store_ids,
    context_indices=training_ids,
    anchor_time=pd.Timestamp('2024-04-01'),
    context_anchor_time=pd.Timestamp('2024-03-01'),
    num_context_samples=len(training_ids),
    num_neighbors=[1],
    data_coverage={'Sales': [['2024-01-01', '2024-05-01']]},
)
```

Here Sales is confirmed complete over the stated range. Use your actual
coverage. The example requests one recent row per linked table, which also
limits sales history. With more neighbors, older snapshots can appear as
dated observations. Prepare a snapshot even for an unknown status at each
requested date so an expired value cannot stand in for the latest one.

Reuse the same prepared tables for requests with the same dates, task and
data versions. Keep the audit and original reports outside the model schema.
Save the snapshot IDs with the data. Rebuild when the inputs, cutoff set or
score policy change. At warehouse scale, compute running totals and backward
time joins in the source and expose the saved tables with `Schema.from_source`.

## Keep every requested account

Confirm who needs a prediction. For all accounts, start with Accounts.
Link People and Businesses for details. A missing profile does not establish
an account's type. For a people-only task, confirm membership independently
and state that business accounts are excluded.

| Account | People.Region | Businesses.Industry | March 1 orders |
| --- | --- | --- | --- |
| A | West | | $20 + $30 |
| B | | Retail | $10 |
| C | | | $5 |

With People as the population, only A gets a prediction. Even a table with
three rows could contain A, B and X instead of C. Compare the complete
keys once per snapshot using the [population example](../../examples/local/prepared_population.py).
Here the profile attributes are static and known throughout the history.

```python
import pandas as pd
from examples.local.prepared_population import Population
from sdm_client import PredictiveQuery, Relationship, Schema

population = Population(
    accounts.ID,
    profiles={'People': people.AccountRef, 'Businesses': businesses.AccountRef},
)
indices = population.indices(pd.Series(['C', 'A', 'A', 'B', 'C']))
schema = Schema.from_data(
    {'Accounts': accounts, 'People': people, 'Businesses': businesses,
     'Orders': orders},
    primary_keys={'Accounts': 'ID', 'People': 'AccountRef',
                  'Businesses': 'AccountRef', 'Orders': 'ID'},
    time_columns={'Orders': 'Sold'},
    relationships=[
        Relationship('People', 'AccountRef', 'Accounts', 'ID'),
        Relationship('Businesses', 'AccountRef', 'Accounts', 'ID'),
        Relationship('Orders', 'Buyer', 'Accounts', 'ID'),
    ],
)
query = PredictiveQuery(
    'PREDICT SUM(Orders.Amount, 0, 1, days) FOR EACH Accounts.ID', schema
)
```

Pass `indices` to `query.materialize` to keep the requested order and repeats.
Read only key columns for the comparison. Use matching types, including
integer signedness. For composite IDs, pass the columns in the same order.
Rebuild the comparison when the data, population or filters change.

`population.coverage` reports missing and extra IDs for each profile.
Before switching to a richer table, confirm its meaning and links, then
pass its name as `replace_with` to `population.indices`. This checks that
every ID occurs exactly once on both sides. It does not change the schema
or query. A missing profile is fine. A null or duplicate ID in an existing
row stops preparation. For changing profiles,
[choose one version per cutoff](#keep-one-tier-per-prediction-date) using
both effective and publication dates before linking.

## Choose tables for customer spending

Start with the catalog, including disconnected tables. For an existing schema,
`schema.metadata_report()` and `schema.link_report()` show columns, keys and
links without reading rows. Building a new schema can itself read data.
Use [cached statistics and a shared read budget](prepared-event-history.md#check-coverage-before-counting-a-day-of-sales)
for any previews. A sample can disprove a link but cannot establish uniqueness
or prove two tables are copies.

Here is a review of an existing `catalog` schema after checking the definitions
and lineage with its owner. Supply the reasons for this particular snapshot.
A new table requires review even when it has no links.

```python
keep = {
    'Customers': 'Who to score, including customers without profiles',
    'Orders': 'Purchases linked by buyer give the amounts and dates',
    'Profiles': 'Tier history, owner confirmed AccountRef means Customers.ID',
}
skip = {
    'ImportLog': 'Job IDs and run status only matter for pipeline tasks',
    'TempOrders': 'Staging copy verified against the order records',
    'Inventory': 'No verified path from SKU to these orders',
    'CustomerVectors': 'Embedding export with unverified inputs and model support',
}

print(catalog.link_report().to_text())
for table in catalog.metadata_report().tables:
    print(table.to_text())
    if table.name in keep:
        print('Use', keep[table.name])
    elif table.name in skip:
        print('Skip', skip[table.name])
    else:
        raise ValueError(f'Review {table.name} with the data owner.')
```

[Compare staged orders](prepared-event-history.md#choose-one-copy-of-each-event)
before leaving them out. Ask about order lines that could link inventory.
For a vector export, check its origin, the availability of original records,
their dates and whether the model accepts those inputs.

If the meaning of a key is unclear, ask before joining. If a source is
filtered, verify its scope. Fetch only the required IDs, columns and changes
for the requested customers up to the last cutoff. Include the state in
effect before the first cutoff. Use source constraints or exact key checks
for that selection. Keep the review with the snapshot and revisit it when
the question, source or filters change.

### Keep one tier per prediction date

A customer changed from Bronze to Gold on March 1. A direct link to all
profile changes can show both tiers in March. Reducing the neighbor count
to one would also remove eligible orders. Instead, give each customer and
cutoff its own `ExampleID` and attach the tier to that example.

| Prediction date | Change known March 1 | Change known March 3 |
| --- | --- | --- |
| February 29 | Bronze | Bronze |
| March 1 | Gold | Bronze |
| March 3 | Gold | Gold |

Use a complete change log where each new tier replaces the previous one.
The latest `ValidFrom` wins among changes already effective and known.
For corrections to that date, the latest `KnownAt` wins. Exact copies count
once. Conflicts at the same two instants stop preparation. A missing profile,
a cleared tier or a known expiry leaves the tier missing. Supply both
`ValidTo` and `ValidToKnownAt` for an expiry. Use one consistent ID type.

Profile selection uses `ExampleID`, `EntityId` and `AsOf` from `cutoffs`.
`events_by_cutoff` also checks `Complete` for order history.
Use the [same cutoff for each order](prepared-event-history.md#keep-corrections-out-of-earlier-examples).
Keep the customer mapping and raw change log outside the prediction schema.
Linking back through a shared customer can expose other examples.

```python
import pandas as pd
from examples.local.prepared_event_sources import events_by_cutoff
from examples.local.prepared_features import profiles_by_cutoff
from sdm_client import RelationalTask, Relationship, Schema

examples = profiles_by_cutoff(
    cutoffs, profiles.rename(columns={'AccountRef': 'EntityId'}),
    customer_ids=pd.Index(customers.ID),
)
history = events_by_cutoff(
    {'Orders': orders.rename(columns={'Buyer': 'EntityId'})}, cutoffs,
    key=['OrderID'], customer='EntityId', date='Sold',
    known_at='Published', amount='Amount',
)
schema = Schema.from_data(
    {'Examples': examples,
     'Orders': history[['ExampleID', 'OrderID', 'Sold', 'Amount']]},
    primary_keys={'Examples': 'ExampleID', 'Orders': ('ExampleID', 'OrderID')},
    time_columns={'Orders': 'Sold'},
    relationships=[Relationship('Orders', 'ExampleID', 'Examples', 'ExampleID')],
)
schema['Examples']['Tier'].stype = 'categorical'
```

Calculate targets on the original orders with
`PREDICT SUM(Orders.Amount, 0, 1, days) FOR EACH Customers.ID`.
Map completed answers to their example IDs in `training` with columns
`ENTITY` and `TARGET`. Use just `ENTITY` in `scoring`. Only include training
answers available by the scoring date.

```python
anchors = cutoffs.set_index('ExampleID').AsOf
request = schema.materialize_examples(
    RelationalTask('regression', 'Examples'),
    training.assign(ANCHOR_TIMESTAMP=anchors.loc[training.ENTITY].array),
    scoring.assign(ANCHOR_TIMESTAMP=anchors.loc[scoring.ENTITY].array),
)
```

Reuse the prepared tables for the same snapshot and cutoffs. Compare
held-out predictions and runtime on the intended workload before adopting
a different set of features.
