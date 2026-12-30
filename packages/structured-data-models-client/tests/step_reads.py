# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""The built-in SQL kit's join path totals withheld, so the core reads each
route a step at a time.

A test whose fake warehouse answers the statement shapes of the
step-by-step reads by their text (a Databricks or Snowflake stand-in) asks
for it. The one-statement reads those warehouses would be sent are held by
their rendered text (`rust/crates/sdm-sql/tests/join_paths.rs`), and run
on DuckDB, SQLite and Postgres by `test_join_paths_in_one_statement.py`.
"""

from __future__ import annotations

import pytest

from sdm_client._rust.sql_kit import KitRun


def withhold_join_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Withholds the kit's join path totals for the rest of the test."""
    declared = KitRun._cores_capabilities

    def capabilities(self: KitRun) -> dict[str, bool]:
        held = declared(self)
        # The public capabilities also declare this flag now; override it
        # explicitly when the core merges the kit's wire capabilities.
        held['join_paths'] = False
        return held

    monkeypatch.setattr(KitRun, '_cores_capabilities', capabilities)
