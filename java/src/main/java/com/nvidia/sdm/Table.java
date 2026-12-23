// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;

/**
 * One table of a schema, as Python's {@code SourceTable}: its name in the schema, the name its
 * source holds it under, its columns in order, its primary key (its columns, empty for none), its
 * time columns, the columns declared unique, and, where keys were checked, how many rows share a
 * key value. A table is plain data: change one with the schema's edits ({@link
 * Schema#withPrimaryKey} and the rest).
 */
public final class Table {
  private final String name;
  private final String sourceName;
  private final List<Column> columns;
  private final List<String> primaryKey;
  private final String timeColumn;
  private final String endTimeColumn;
  private final Long duplicateKeys;
  private final List<java.util.Map<String, Object>> calculatedColumns;
  private final List<String> uniqueColumns;
  private final List<String> laterTimeColumns;

  /**
   * How many rows hold no value of its time column, where its source was described with keys
   * checked and counts such rows itself ({@code count_rows} with {@code is_null}); null where not
   * counted. Held, as Python holds {@code _null_time_rows}, for the core.
   */
  private final Long nullTimeRows;

  /** Where its types and key came from, as the schema that handed it out recorded it; null for none. */
  private final Marks marks;

  /** Whether the client picked the key, and the columns whose type the caller gave (null: not known). */
  private record Marks(boolean keyInferred, java.util.Set<String> declared) {}

  Table(String name, String sourceName, List<Column> columns, List<String> primaryKey, String timeColumn, Long duplicateKeys) {
    this(name, sourceName, columns, primaryKey, timeColumn, null, duplicateKeys);
  }

  Table(
      String name,
      String sourceName,
      List<Column> columns,
      List<String> primaryKey,
      String timeColumn,
      String endTimeColumn,
      Long duplicateKeys) {
    this(name, sourceName, columns, primaryKey, timeColumn, endTimeColumn, duplicateKeys, List.of());
  }

  Table(String name, String sourceName, List<Column> columns, List<String> primaryKey, String timeColumn, String endTimeColumn, Long duplicateKeys, List<java.util.Map<String, Object>> calculatedColumns) {
    this(name, sourceName, columns, primaryKey, timeColumn, endTimeColumn, duplicateKeys, calculatedColumns, List.of());
  }

  Table(String name, String sourceName, List<Column> columns, List<String> primaryKey, String timeColumn,
      String endTimeColumn, Long duplicateKeys, List<java.util.Map<String, Object>> calculatedColumns,
      List<String> uniqueColumns) {
    this(name, sourceName, columns, primaryKey, timeColumn, endTimeColumn, duplicateKeys, calculatedColumns,
        uniqueColumns, List.of());
  }

  Table(String name, String sourceName, List<Column> columns, List<String> primaryKey, String timeColumn,
      String endTimeColumn, Long duplicateKeys, List<java.util.Map<String, Object>> calculatedColumns,
      List<String> uniqueColumns, List<String> laterTimeColumns) {
    this(name, sourceName, columns, primaryKey, timeColumn, endTimeColumn, duplicateKeys, calculatedColumns,
        uniqueColumns, laterTimeColumns, null);
  }

  Table(String name, String sourceName, List<Column> columns, List<String> primaryKey, String timeColumn,
      String endTimeColumn, Long duplicateKeys, List<java.util.Map<String, Object>> calculatedColumns,
      List<String> uniqueColumns, List<String> laterTimeColumns, Long nullTimeRows) {
    this.calculatedColumns = calculatedColumns.stream().map(java.util.Map::copyOf).toList();
    this.uniqueColumns = List.copyOf(uniqueColumns);
    this.laterTimeColumns = List.copyOf(laterTimeColumns);
    this.name = Objects.requireNonNull(name, "name");
    this.sourceName = sourceName;
    this.columns = List.copyOf(columns);
    this.primaryKey = List.copyOf(primaryKey);
    this.timeColumn = timeColumn;
    this.endTimeColumn = endTimeColumn;
    this.duplicateKeys = duplicateKeys;
    this.nullTimeRows = nullTimeRows;
    this.marks = null;
  }

  /** {@code table} carrying {@code marks}. */
  private Table(Table table, Marks marks) {
    this.name = table.name;
    this.sourceName = table.sourceName;
    this.columns = table.columns;
    this.primaryKey = table.primaryKey;
    this.timeColumn = table.timeColumn;
    this.endTimeColumn = table.endTimeColumn;
    this.duplicateKeys = table.duplicateKeys;
    this.nullTimeRows = table.nullTimeRows;
    this.calculatedColumns = table.calculatedColumns;
    this.uniqueColumns = table.uniqueColumns;
    this.laterTimeColumns = table.laterTimeColumns;
    this.marks = marks;
  }

  /** This table, its report saying where its types and key came from, as its schema recorded it. */
  Table marked(boolean keyInferred, java.util.Set<String> declared) {
    return new Table(this, new Marks(keyInferred, declared == null ? null : java.util.Set.copyOf(declared)));
  }

  List<java.util.Map<String, Object>> calculatedColumns() { return calculatedColumns; }

  /**
   * Snapshot metadata locally, without reading rows: a table of a schema marked with where its types
   * and key came from, where the schema recorded it.
   */
  public TableMetadata metadataReport() {
    return marks == null ? metadataReport(false, null) : metadataReport(marks.keyInferred(), marks.declared());
  }

  /**
   * {@link #metadataReport()}, marked with where the types and the key came from: {@code declared}
   * names the columns whose type the caller gave, null where that is not known.
   */
  TableMetadata metadataReport(boolean keyInferred, java.util.Set<String> declared) {
    return new TableMetadata(name, columns.stream().map(c -> new ColumnMetadata(c.name(), c.dtype(), c.stype(),
        declared == null ? null : !declared.contains(c.name()))).toList(), primaryKey, timeColumn, endTimeColumn,
        keyInferred);
  }

  /** The table's name in the schema, which queries use. */
  public String name() {
    return name;
  }

  /** The name the source holds it under. */
  public String sourceName() {
    return sourceName;
  }

  /** Its columns, in order. */
  public List<Column> columns() {
    return columns;
  }

  /**
   * The column named {@code name}.
   *
   * @throws StructuredDataException {@code INVALID_REQUEST} when the table has no such column
   */
  public Column column(String name) {
    for (Column column : columns) {
      if (column.name().equals(name)) {
        return column;
      }
    }
    throw new StructuredDataException(
        "table " + this.name + " has no column " + name,
        "INVALID_REQUEST",
        java.util.Map.of("table", this.name, "column", String.valueOf(name)),
        null);
  }

  /** Its primary key's columns, in order; empty when it has none. */
  public List<String> primaryKey() {
    return primaryKey;
  }

  /** The columns declared unique, in order; a relationship may point at one, as at the key. */
  public List<String> uniqueColumns() {
    return uniqueColumns;
  }

  /** Its exclusive end-time column, when declared. */
  public Optional<String> endTimeColumn() { return Optional.ofNullable(endTimeColumn); }

  /** Its time column, when it has one: the first, which says when a row is known. */
  public Optional<String> timeColumn() {
    return Optional.ofNullable(timeColumn);
  }

  /**
   * Its other time columns, after {@link #timeColumn()}, in order; empty when it has none. A query's
   * {@code ON} can name one, and its values after an example's date are blanked in the model input.
   */
  public List<String> laterTimeColumns() {
    return laterTimeColumns;
  }

  /** How many rows share a key value, when keys were checked. */
  public OptionalLong duplicateKeys() {
    return duplicateKeys == null ? OptionalLong.empty() : OptionalLong.of(duplicateKeys);
  }

  Long duplicateKeysOrNull() {
    return duplicateKeys;
  }

  /** How many rows hold no value of its time column, as counted; null where not counted. */
  Long nullTimeRowsOrNull() {
    return nullTimeRows;
  }

  @Override
  public boolean equals(Object other) {
    return other instanceof Table table
        && name.equals(table.name)
        && calculatedColumns.equals(table.calculatedColumns)
        && Objects.equals(sourceName, table.sourceName)
        && columns.equals(table.columns)
        && primaryKey.equals(table.primaryKey)
        && uniqueColumns.equals(table.uniqueColumns)
        && Objects.equals(timeColumn, table.timeColumn)
        && laterTimeColumns.equals(table.laterTimeColumns)
        && Objects.equals(endTimeColumn, table.endTimeColumn)
        && Objects.equals(duplicateKeys, table.duplicateKeys)
        && Objects.equals(nullTimeRows, table.nullTimeRows);
  }

  @Override
  public int hashCode() {
    return Objects.hash(name, sourceName, columns, primaryKey, uniqueColumns, timeColumn, laterTimeColumns,
        endTimeColumn, duplicateKeys, calculatedColumns, nullTimeRows);
  }

  @Override
  public String toString() {
    return "Table(" + name + ", " + columns + ", primaryKey=" + primaryKey + ", timeColumn="
        + timeColumn + ")";
  }
}
