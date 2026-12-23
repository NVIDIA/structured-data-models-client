// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import java.util.List;
import java.util.stream.Collectors;

/** Relationships in existing descriptor order. */
public record LinkReport(List<LinkMetadata> links) {
  public LinkReport { links = List.copyOf(links); }
  public String toText() { return links.stream().map(v -> end(v.sourceTable(), v.sourceColumn())
      + " -> " + end(v.targetTable(), v.targetColumn())).collect(Collectors.joining("\n")); }

  /** One end of a link: {@code table.column}, or {@code table (a, b)} for a key of several columns. */
  private static String end(String table, String column) {
    return column.startsWith("(") ? table + " " + column : table + "." + column;
  }
}
