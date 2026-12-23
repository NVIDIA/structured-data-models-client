// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/** Column decisions for one schema. Grants require a purpose and never override a secret. */
public final class ColumnPermissions {
  private final Map<String, Map<String, Object>> decisions = new LinkedHashMap<>();

  /** Exclude the whole table, even when the column has an innocuous name. */
  public ColumnPermissions secret(String table, String column) {
    return add(table, column, "secret");
  }

  /** Omit just this column. */
  public ColumnPermissions exclude(String table, String column) {
    return add(table, column, "exclude");
  }

  /** Approve this identifier only as a record key. */
  public ColumnPermissions allowKey(String table, String column, String purpose) {
    return add(table, column, Map.of("key", purpose));
  }

  /** Approve this column as a feature for the stated purpose. */
  public ColumnPermissions allowFeature(String table, String column, String purpose) {
    return add(table, column, Map.of("feature", purpose));
  }

  private ColumnPermissions add(String table, String column, Object rule) {
    var rules = decisions.computeIfAbsent(Objects.requireNonNull(table), ignored -> new LinkedHashMap<>());
    if (rules.putIfAbsent(Objects.requireNonNull(column), rule) != null) {
      throw new IllegalArgumentException("Duplicate permission for " + table + "." + column);
    }
    return this;
  }

  Map<String, Map<String, Object>> snapshot() {
    Map<String, Map<String, Object>> copy = new LinkedHashMap<>();
    decisions.forEach((name, rules) -> copy.put(name, Map.copyOf(rules)));
    return Map.copyOf(copy);
  }
}
