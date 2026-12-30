// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * A relationship between two tables, as Python's {@code Relationship}: a foreign key in {@code
 * sourceTable} holding values of a key, or of a column declared unique, of {@code targetTable}.
 * One column a side takes four arguments. A link of several columns pairs each source column with
 * the target column it names ({@link #of}); two relationships with the same pairs in another order
 * are equal.
 *
 * @param sourceTable the table holding the foreign key
 * @param columns each source column to the target column it names, read-only, in the order given
 * @param targetTable the table it points at
 */
public record Relationship(String sourceTable, Map<String, String> columns, String targetTable) {
  /** Requires every part and at least one pair. */
  public Relationship {
    Objects.requireNonNull(sourceTable, "sourceTable");
    Objects.requireNonNull(columns, "columns");
    Objects.requireNonNull(targetTable, "targetTable");
    if (columns.isEmpty()) throw new IllegalArgumentException("a relationship pairs at least one column");
    Map<String, String> pairs = new LinkedHashMap<>();
    columns.forEach((source, target) -> pairs.put(
        Objects.requireNonNull(source, "a source column"), Objects.requireNonNull(target, "a target column")));
    columns = Collections.unmodifiableMap(pairs);
  }

  /** One column a side: {@code sourceTable.sourceColumn} holds values of {@code targetTable.targetColumn}. */
  public Relationship(String sourceTable, String sourceColumn, String targetTable, String targetColumn) {
    this(sourceTable, one(sourceColumn, targetColumn), targetTable);
  }

  /**
   * A link of several columns: each column of {@code sourceTable} to the column of {@code
   * targetTable} it names, such as {@code Relationship.of("Sales", Map.of("StoreKey", "StoreKey",
   * "Month", "Month"), "Budget")}.
   */
  public static Relationship of(String sourceTable, Map<String, String> columns, String targetTable) {
    return new Relationship(sourceTable, columns, targetTable);
  }

  /**
   * The foreign key's column, of a link of one column.
   *
   * @throws IllegalStateException for a link of several columns, whose pairs are {@link #columns()}
   */
  public String sourceColumn() {
    return single().getKey();
  }

  /**
   * The column it points at, of a link of one column.
   *
   * @throws IllegalStateException for a link of several columns, whose pairs are {@link #columns()}
   */
  public String targetColumn() {
    return single().getValue();
  }

  /** As a record of four parts for one column; the pairs, in order, for several. */
  @Override
  public final String toString() {
    if (columns.size() > 1) {
      return "Relationship[sourceTable=" + sourceTable + ", columns=" + columns + ", targetTable="
          + targetTable + "]";
    }
    return "Relationship[sourceTable=" + sourceTable + ", sourceColumn=" + sourceColumn()
        + ", targetTable=" + targetTable + ", targetColumn=" + targetColumn() + "]";
  }

  private Map.Entry<String, String> single() {
    if (columns.size() > 1) {
      throw new IllegalStateException(
          this + " is a link of several columns: its pairs are columns()");
    }
    return columns.entrySet().iterator().next();
  }

  private static Map<String, String> one(String sourceColumn, String targetColumn) {
    return Map.of(Objects.requireNonNull(sourceColumn, "sourceColumn"),
        Objects.requireNonNull(targetColumn, "targetColumn"));
  }
}
