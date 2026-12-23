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
| Statuses | Use `Status` from `ValidFrom` inclusive, once `KnownAt` has passed. A missing `ValidTo` means the status is still open. Otherwise the status ends at `ValidTo` exclusive, once `ValidToKnownAt` has passed. Supply nonoverlapping intervals. A gap leaves the status unknown and keeps the store. |
| Scores | Omitted by default. For a task needing a previous prediction, pass `scores` and an explicit `score_model` version. Use only the latest eligible `Score` from that `Model`. |

A February sales report published March 3 repeats the sale. Keep the original
sale. Never add a report to its source events or use a monthly report as a
lifetime total. The helper warns when it excludes reports with no publication
date. Without either complete history or a suitable report, spend stays missing.

Status tables often fill `ValidTo` only when the next status arrives. Record
that time in `ValidToKnownAt`, so a status that later ended looks the same at
an earlier cutoff as one that is still open. The audit also shows `ValidTo`
only once it was known. Every recorded end needs a publication date. If an
end was scheduled and known at the start, use the status publication date.
The helper excludes statuses with no
`ValidFrom` or `KnownAt` and warns about them too.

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
