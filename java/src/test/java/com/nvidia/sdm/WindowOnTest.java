// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.time.LocalDate;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * One clock per window ({@code docs/development/designs/window-clock.md}), as Python's
 * {@code test_window_on.py}: products bought are timed by their order; with products timed too,
 * the query is refused until {@link PredictiveQuery#windowOn} picks one.
 */
class WindowOnTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final String QUERY = "PREDICT COUNT(products.*, 0, 30, days) FOR EACH customers.cid";
  /** Each order: its customer and its day from ANCHOR. */
  static final long[][] ORDERS = {{0, 5}, {0, 40}, {1, 10}, {1, -5}, {2, 29}, {2, 31}, {3, 1}};
  /** Each item: its order and its product. */
  static final long[][] ITEMS = {{0, 0}, {0, 1}, {1, 2}, {2, 1}, {2, 1}, {3, 3}, {4, 0}, {5, 2}, {6, 3}};
  /** Each product's creation day from ANCHOR. */
  static final long[] CREATED = {2, 50, 20, -10};

  static Schema schema(boolean productsTimed) {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        tables.put("customers", table(allocator, Map.of("cid", longs(0, 1, 2, 3)), Set.of()));
        Map<String, long[]> orders = new LinkedHashMap<>();
        orders.put("oid", index(ORDERS.length));
        orders.put("cid", column(ORDERS, 0));
        orders.put("placed", column(ORDERS, 1));
        tables.put("orders", table(allocator, orders, Set.of("placed")));
        Map<String, long[]> items = new LinkedHashMap<>();
        items.put("iid", index(ITEMS.length));
        items.put("oid", column(ITEMS, 0));
        items.put("pid", column(ITEMS, 1));
        tables.put("items", table(allocator, items, Set.of()));
        Map<String, long[]> products = new LinkedHashMap<>();
        products.put("pid", index(CREATED.length));
        // Untimed products hold no time column at all: Java reads a lone
        // timestamp column as the table's time.
        if (productsTimed) products.put("created", CREATED);
        tables.put("products", table(allocator, products, Set.of("created")));
        Schema schema = Schema.fromData(tables)
            .withPrimaryKey("customers", "cid").withPrimaryKey("orders", "oid")
            .withPrimaryKey("items", "iid").withPrimaryKey("products", "pid")
            .withTimeColumn("orders", "placed")
            .withRelationships(List.of(
                new Relationship("orders", "cid", "customers", "cid"),
                new Relationship("items", "oid", "orders", "oid"),
                new Relationship("items", "pid", "products", "pid")));
        return productsTimed ? schema.withTimeColumn("products", "created") : schema;
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** Each customer's label at ANCHOR. */
  static Map<Long, Long> labels(PredictiveQuery query, Schema schema) {
    Map<Long, Long> out = new TreeMap<>();
    try (Table output = query.labels(schema, LabelsOptions.builder(10).anchorTime(ANCHOR).build());
        FieldVector ids = output.getVectorCopy(0);
        FieldVector targets = output.getVectorCopy(2)) {
      for (int i = 0; i < output.getRowCount(); i++) {
        out.put(((Number) ids.getObject(i)).longValue(), Math.round(((Number) targets.getObject(i)).doubleValue()));
      }
    }
    return out;
  }

  /** Distinct products each customer bought, counted where {@code byOrder} or creation is in the window. */
  static Map<Long, Long> expected(Set<Long> customers, boolean byOrder) {
    Map<Long, Set<Long>> bought = new TreeMap<>();
    for (long c : customers) bought.put(c, new HashSet<>());
    for (long[] item : ITEMS) {
      long[] order = ORDERS[(int) item[0]];
      long day = byOrder ? order[1] : CREATED[(int) item[1]];
      if (day > 0 && day <= 30) bought.get(order[0]).add(item[1]);
    }
    Map<Long, Long> out = new TreeMap<>();
    bought.forEach((c, products) -> out.put(c, (long) products.size()));
    return out;
  }

  @Test
  void productsBoughtAreTimedByTheirOrder() {
    Map<Long, Long> got = labels(PredictiveQuery.parse(QUERY), schema(false));
    assertFalse(got.isEmpty());
    assertEquals(expected(got.keySet(), true), got);
  }

  @Test
  void twoClocksAreRefusedUntilWindowOnPicksOne() {
    Schema schema = schema(true);
    StructuredDataException refused =
        assertThrows(StructuredDataException.class, () -> labels(PredictiveQuery.parse(QUERY), schema));
    assertTrue(refused.getMessage().contains("window_on"), refused.getMessage());
    Map<Long, Long> byOrder = labels(PredictiveQuery.parse(QUERY).windowOn("orders"), schema);
    assertEquals(expected(byOrder.keySet(), true), byOrder);
    Map<Long, Long> byCreation = labels(PredictiveQuery.parse(QUERY).windowOn("products"), schema);
    assertEquals(expected(byCreation.keySet(), false), byCreation);
  }

  @Test
  void windowOnNamesATable() {
    assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(QUERY).windowOn(" "));
    assertEquals("orders", PredictiveQuery.parse(QUERY).windowOn("orders").windowOn());
  }

  static long[] longs(long... values) {
    return values;
  }

  static long[] index(int n) {
    long[] out = new long[n];
    for (int i = 0; i < n; i++) out[i] = i;
    return out;
  }

  static long[] column(long[][] rows, int at) {
    long[] out = new long[rows.length];
    for (int i = 0; i < rows.length; i++) out[i] = rows[i][at];
    return out;
  }

  /** A table of whole numbers; the columns {@code days} names are times, days from ANCHOR. */
  static Table table(RootAllocator allocator, Map<String, long[]> columns, Set<String> days) {
    List<FieldVector> vectors = new ArrayList<>();
    try {
      for (var column : columns.entrySet()) {
        long[] values = column.getValue();
        if (days.contains(column.getKey())) {
          TimeStampMilliVector vector = new TimeStampMilliVector(column.getKey(), allocator);
          vectors.add(vector);
          vector.allocateNew();
          for (int i = 0; i < values.length; i++)
            vector.setSafe(i, ANCHOR.plusDays(values[i]).toEpochDay() * 86_400_000L + 3_600_000L);
          vector.setValueCount(values.length);
        } else {
          BigIntVector vector = new BigIntVector(column.getKey(), allocator);
          vectors.add(vector);
          vector.allocateNew();
          for (int i = 0; i < values.length; i++) vector.setSafe(i, values[i]);
          vector.setValueCount(values.length);
        }
      }
      return new Table(vectors);
    } finally {
      vectors.forEach(FieldVector::close);
    }
  }
}
