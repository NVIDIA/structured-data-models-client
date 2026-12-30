// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import java.util.List;
import java.util.ArrayList;

/**
 * A detached table descriptor without row data. {@code primaryKeyInferred}: the client picked the
 * key itself, rather than the caller or the source's own primary key.
 */
public record TableMetadata(String name, List<ColumnMetadata> columns, List<String> primaryKey, String timeColumn,
    String endTimeColumn, boolean primaryKeyInferred) {
  /** A table whose key is not marked inferred. */
  public TableMetadata(String name, List<ColumnMetadata> columns, List<String> primaryKey, String timeColumn,
      String endTimeColumn) {
    this(name, columns, primaryKey, timeColumn, endTimeColumn, false);
  }
  public TableMetadata(String name, List<ColumnMetadata> columns, List<String> primaryKey, String timeColumn) {
    this(name, columns, primaryKey, timeColumn, null);
  }
  public TableMetadata { columns = List.copyOf(columns); primaryKey = List.copyOf(primaryKey); }
  public String toText() {
    List<String> lines = new ArrayList<>(); lines.add(name);
    for (ColumnMetadata column : columns) {
      List<String> flags = new ArrayList<>();
      if (primaryKey.contains(column.name())) {
        flags.add("primary key");
        if (primaryKeyInferred) flags.add("inferred");
      }
      if (column.name().equals(timeColumn)) flags.add("time column");
      if (column.name().equals(endTimeColumn)) flags.add("end time column");
      lines.add("  " + column.said() + (flags.isEmpty() ? "" : " (" + String.join(", ", flags) + ")"));
    }
    return String.join("\n", lines);
  }
}
