<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Nested counts in entity filters

An entity filter can count orders whose own items satisfy another count:

```sql
PREDICT SUM(sales.amount, 0, 30, days)
FOR EACH customers.id
WHERE COUNT(orders.* WHERE orders.status = 'paid'
    AND COUNT(items.* WHERE items.product = 'X', -INF, 0) > 0,
    -INF, 0) > 0
```

The inner count follows the chosen relationship from each order to its items.
A paid order without X and another unpaid order with X do not qualify together.
Several matching items still contribute only one qualifying order.

Both windows use the example's cutoff, including historical context examples.
They do not restart at the order's timestamp. Each window keeps its stated
`(start, end]` boundaries and requires a time column. Missing matches give zero.
Confirmed recording coverage must include the inner table as well.

The outer counted table needs a primary key to identify each row. Ambiguous
implicit comparisons on an event table and its descendant require either a
nested count for the same-row meaning or separate counts for independent
matches. Single-table conditions and independent explicit counts keep their rules.

Any aggregation but `LIST_DISTINCT` can sit in another's filter, in the entity
filter and in the target. In the target, the inner window must
cover the outer one in the same unit, and a forecast moves both windows at
each step. `ASSUMING` still refuses it. The reading uses the shared label
reader on SQL and custom Sources, independently of model neighborhood limits.
Recursive reads account for retained outer rows.
