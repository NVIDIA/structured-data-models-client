# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit inputs to a static outcome calculation."""

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, kw_only=True)
class StaticRangeTarget:
    """Sum event amounts per entity over its own start and end dates.

    Both tables must have stable primary keys. Product keys match events to
    entities without adding a relationship. ``bounds`` names included ends,
    and ``overlap`` either counts a sale once in each period or refuses overlaps.
    A date includes its whole calendar day. A timestamp denotes an exact instant.
    ``timezone`` interprets dates and timestamps without an offset.
    Non-UTC policies require explicitly zoned event timestamps so label and
    feature cutoffs agree. Period dates may remain unzoned.

    ``observed_start`` and ``observed_end`` are pandas timestamps bounding the
    event history the caller confirms is complete. Incomplete periods and periods
    containing missing amounts do not produce training labels.
    """

    entity_table: str
    event_table: str
    amount_column: str
    entity_product_key: str
    event_product_key: str
    event_time_column: str
    start_column: str
    end_column: str
    bounds: Literal['both', 'left', 'right', 'neither']
    overlap: Literal['each', 'reject']
    timezone: str
    observed_start: Any
    observed_end: Any
