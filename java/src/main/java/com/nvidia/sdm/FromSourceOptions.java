// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * What {@link Schema#fromSource(Source, FromSourceOptions)} is told beside its source, as Python's
 * {@code Schema.from_source} takes it: the tables to describe (each by the name the schema gives
 * it and the name the source holds it under; none named, every table the source holds), the
 * primary keys, unique columns and time columns (one or several) the caller declares, the
 * relationships in place of the declared and inferred ones, and whether keys are checked against
 * every row. The core takes or refuses each, by name; this holds them as given.
 *
 * <pre>{@code
 * FromSourceOptions options = FromSourceOptions.builder()
 *     .table("customers", "adventureworks_customers")
 *     .table("orders", "adventureworks_orders")
 *     .timeColumn("orders", "order_date")
 *     .build();
 * }</pre>
 */
public final class FromSourceOptions {
  private final Map<String, String> tables;
  private final Map<String, List<String>> primaryKeys;
  private final Map<String, List<String>> uniqueColumns;
  /** Each table's time column, its time columns as a list, or null for none. */
  private final Map<String, Object> timeColumns;
  private final Map<String, Map<String, String>> timestampFormats;
  private final List<Relationship> relationships;
  private final boolean checkKeys;
  private final Map<String, Map<String, Object>> permissions;

  private FromSourceOptions(Builder builder) {
    this.timestampFormats = new LinkedHashMap<>();
    builder.timestampFormats.forEach((table, formats) -> timestampFormats.put(table, Map.copyOf(formats)));
    this.tables = new LinkedHashMap<>(builder.tables);
    this.primaryKeys = new LinkedHashMap<>(builder.primaryKeys);
    this.uniqueColumns = new LinkedHashMap<>(builder.uniqueColumns);
    this.timeColumns = new LinkedHashMap<>(builder.timeColumns);
    this.relationships = builder.relationships == null ? null : List.copyOf(builder.relationships);
    this.checkKeys = builder.checkKeys;
    this.permissions = builder.permissions.snapshot();
  }

  /** No table named, nothing declared, keys checked. */
  public static FromSourceOptions defaults() {
    return builder().build();
  }

  public static Builder builder() {
    return new Builder();
  }

  /** The source as the contract's {@code SourceSpec} JSON value. */
  Map<String, Object> spec(Source provider, Map<String, List<String>> projection, Map<String, Object> reviewed) {
    List<Object> named = new ArrayList<>();
    tables.forEach(
        (name, source) -> {
          Map<String, Object> table = new LinkedHashMap<>();
          table.put("name", name);
          table.put("source", Map.of("source", List.of(source)));
          if (projection.containsKey(name)) table.put("columns", projection.get(name));
          named.add(table);
        });
    Map<String, Object> keys = new LinkedHashMap<>();
    primaryKeys.forEach((table, key) -> keys.put(table, given(key)));
    Map<String, Object> times = new LinkedHashMap<>();
    timeColumns.forEach((table, column) -> times.put(table, given(column)));
    Map<String, Object> spec = new LinkedHashMap<>();
    if (!timestampFormats.isEmpty()) spec.put("timestamp_formats", timestampFormats);
    var labels = provider.columnSensitivity();
    Schema.checkSensitivity(labels);
    if (!permissions.isEmpty() || !labels.isEmpty() || !reviewed.isEmpty()) {
      spec.put("input_policy", Map.of(
          "permissions", permissions, "sensitivity", labels, "reviewed", reviewed));
    }
    spec.put("tables", named);
    spec.put("primary_keys", keys);
    if (!uniqueColumns.isEmpty()) {
      Map<String, Object> unique = new LinkedHashMap<>();
      uniqueColumns.forEach((table, columns) -> unique.put(table, given(columns)));
      spec.put("unique_columns", unique);
    }
    spec.put("time_columns", times);
    if (relationships != null) {
      spec.put("relationships", Schema.links(relationships));
    }
    return spec;
  }

  /** A value as the contract's {@code Given} writes one the host can write faithfully. */
  static Map<String, Object> given(Object value) {
    Map<String, Object> given = new LinkedHashMap<>();
    given.put("value", value);
    return given;
  }

  Schema applyFormats(Schema schema) {
    for (var table : timestampFormats.entrySet()) {
      for (var column : table.getValue().entrySet()) {
        schema = schema.withTimestampFormat(table.getKey(), column.getKey(), column.getValue());
      }
    }
    return schema;
  }

  boolean checkKeys() {
    return checkKeys;
  }

  /** Builds {@link FromSourceOptions}. */
  public static final class Builder {
    private final Map<String, String> tables = new LinkedHashMap<>();
    private final Map<String, List<String>> primaryKeys = new LinkedHashMap<>();
    private final Map<String, List<String>> uniqueColumns = new LinkedHashMap<>();
    private final Map<String, Object> timeColumns = new LinkedHashMap<>();
    private final Map<String, Map<String, String>> timestampFormats = new LinkedHashMap<>();
    private List<Relationship> relationships;
    private boolean checkKeys = true;
    private ColumnPermissions permissions = new ColumnPermissions();

    /** Apply the column decisions before asking for previews or samples. */
    public Builder columnPermissions(ColumnPermissions permissions) {
      this.permissions = Objects.requireNonNull(permissions);
      return this;
    }

    private Builder() {}

    /** Describes the source's table {@code sourceName} as the schema's table {@code name}. */
    public Builder table(String name, String sourceName) {
      tables.put(Objects.requireNonNull(name, "name"), Objects.requireNonNull(sourceName, "sourceName"));
      return this;
    }

    /** Describes the source's table {@code name} under its own name. */
    public Builder table(String name) {
      return table(name, name);
    }

    /** Declares {@code table}'s primary key: its column, or its columns in order. */
    public Builder primaryKey(String table, String... columns) {
      primaryKeys.put(Objects.requireNonNull(table, "table"), List.copyOf(Arrays.asList(columns)));
      return this;
    }

    /**
     * Declares {@code columns} of {@code table} unique, in order; a relationship may point at one,
     * as at the key. A source's own unique constraint declares none.
     */
    public Builder uniqueColumns(String table, String... columns) {
      uniqueColumns.put(Objects.requireNonNull(table, "table"), List.copyOf(Arrays.asList(columns)));
      return this;
    }

    /** Declares {@code table}'s time column. */
    public Builder timeColumn(String table, String column) {
      timeColumns.put(Objects.requireNonNull(table, "table"), Objects.requireNonNull(column, "column"));
      return this;
    }

    /**
     * Declares {@code table}'s time columns, in order. The first says when a row is known: the
     * anchor cuts by it, and a query that needs a date and names none uses it. A query's {@code ON}
     * can name a later one, and its values after an example's date are blanked in the model input.
     */
    public Builder timeColumns(String table, String... columns) {
      timeColumns.put(Objects.requireNonNull(table, "table"), List.copyOf(Arrays.asList(columns)));
      return this;
    }

    /** Reads a time column with the specified date pattern or Unix epoch unit. */
    public Builder timestampFormat(String table, String column, String format) {
      timestampFormats.computeIfAbsent(Objects.requireNonNull(table), ignored -> new LinkedHashMap<>())
          .put(Objects.requireNonNull(column), Objects.requireNonNull(format));
      return this;
    }

    /** Declares {@code table} has no time column, as Python's {@code None} does. */
    public Builder noTimeColumn(String table) {
      timeColumns.put(Objects.requireNonNull(table, "table"), null);
      return this;
    }

    /** The relationships, in place of the declared and inferred ones; empty says none. */
    public Builder relationships(List<Relationship> relationships) {
      this.relationships = List.copyOf(relationships);
      return this;
    }

    /** Whether each key is checked against every row (one full scan per table); default true. */
    public Builder checkKeys(boolean checkKeys) {
      this.checkKeys = checkKeys;
      return this;
    }

    public FromSourceOptions build() {
      return new FromSourceOptions(this);
    }
  }
}
