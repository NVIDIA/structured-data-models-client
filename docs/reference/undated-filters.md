<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Filters over undated values

A time-window query can filter a table whose rows have no assigned time
column. For example, a sales query may select examples using a linked store's
current status. That status is used at every example date. It does not say what
the store's status was at a historical anchor or during its answer window.

For an accepted query that reads such a filter, `materialize()` and `labels()`
give this nonblocking notice, then continue with the same filtering and labels:

> [UNDATED_FILTER_VALUES] This filter uses supplied values for all dates. Historical values are not reconstructed.

The notice is given once per query configuration on the query or reusable
materializer. It is shared between labels and materialization, and is not
repeated for rows, batches, changed sample sizes, or unchanged reruns. Changing
the query, chosen link path, or schema's column, key, relationship, or time-column
configuration permits another notice. A new query object has its own lifetime.

Historical status requires recorded history prepared for the intended date.
Assigning a timestamp alone does not reconstruct overwritten values. This
notice does not add support for a filter the query validator refuses.

Python callers can suppress just this notice using the existing warning filter:

```python
import warnings
from sdm_client.core.warnings import SDMWarning

warnings.filterwarnings(
    'ignore', message=r'\[UNDATED_FILTER_VALUES\]', category=SDMWarning
)
```

Java writes the same code and message at `WARN` to the SLF4J logger
`com.nvidia.sdm.warnings`. Configure the application's logging backend to filter
that message, or disable that logger to suppress all client notices. Suppression
does not change results. An ignored notice still counts as given for the
unchanged configuration.
