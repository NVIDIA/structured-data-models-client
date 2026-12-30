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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The date a window counts by, as Python's {@code test_window_on.py}. Products with no date are
 * counted by their order's date, named with {@code ON}. Products with a date of their own count by
 * it; an order's date for them is refused. A middle table's date plays no part.
 */
class WindowOnTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  /** Each customer's products, along the route customers, orders, items, products. */
  static final String QUERY = "PREDICT COUNT(orders.cid -> orders.oid -> items.oid -> items.pid -> products.pid "
      + "-> products.*, 0, 30, days) FOR EACH customers.cid";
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

  /** {@code query} with its window counting by {@code date}. */
  static String on(String query, String date) {
    return query.replace(", 0, 30, days)", ", 0, 30, days ON " + date + ")");
  }

  /**
   * Distinct products bought, counted where the date counted by is in the window: the order's
   * date or the product's own. An order's date does not gate a product counted by its own.
   */
  static Map<Long, Long> expected(Set<Long> customers, boolean byOrder) {
    Map<Long, Set<Long>> bought = new TreeMap<>();
    for (long c : customers) bought.put(c, new HashSet<>());
    var lower = ANCHOR.atStartOfDay();
    var upper = ANCHOR.plusDays(30).atStartOfDay();
    for (long[] item : ITEMS) {
      long[] order = ORDERS[(int) item[0]];
      var placed = ANCHOR.plusDays(order[1]).atTime(1, 0);
      var clock = byOrder ? placed : ANCHOR.plusDays(CREATED[(int) item[1]]).atTime(1, 0);
      if (clock.isAfter(lower) && !clock.isAfter(upper))
        bought.get(order[0]).add(item[1]);
    }
    Map<Long, Long> out = new TreeMap<>();
    bought.forEach((c, products) -> out.put(c, (long) products.size()));
    return out;
  }

  /**
   * Products with no date are counted by the date of their order, named with {@code ON}.
   *
   * <p>Assumptions: orders are the one timed table on the route; products have no time column.
   */
  @Test
  void productsBoughtAreTimedByTheirOrder() {
    Map<Long, Long> got = labels(PredictiveQuery.parse(on(QUERY, "orders.placed")), schema(false));
    assertFalse(got.isEmpty());
    assertEquals(expected(got.keySet(), true), got);
  }

  /**
   * With no {@code ON}, products with a date of their own count by it, whenever their order is
   * placed.
   *
   * <p>Assumptions: a middle table's date plays no part. Product 2, created on day 20, counts for
   * customers 0 and 2, though they order it on days 40 and 31, after the window.
   */
  @Test
  void timedProductsAreCountedByTheirOwnTime() {
    Map<Long, Long> byCreation = labels(PredictiveQuery.parse(QUERY), schema(true));
    assertEquals(Map.of(0L, 2L, 1L, 0L, 2L, 2L, 3L, 0L), byCreation);
    assertEquals(expected(byCreation.keySet(), false), byCreation);
  }

  /**
   * Products with a date of their own are not counted by their order's date: {@code ON
   * orders.placed} is refused.
   *
   * <p>Assumptions: products and orders each have a time column.
   */
  @Test
  void timedProductsAreNotCountedByTheirOrderDate() {
    var refused = assertThrows(StructuredDataException.class,
        () -> labels(PredictiveQuery.parse(on(QUERY, "orders.placed")), schema(true)));
    assertEquals("PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE", refused.details().get("reason"), refused.getMessage());
  }

  /**
   * {@code ON products.created} counts the products created in the window, as leaving it out does.
   *
   * <p>Assumptions: {@code products.created} is the one date of products.
   */
  @Test
  void onPicksTheProductCreationDate() {
    Map<Long, Long> byCreation = labels(PredictiveQuery.parse(on(QUERY, "products.created")), schema(true));
    assertEquals(Map.of(0L, 2L, 1L, 0L, 2L, 2L, 3L, 0L), byCreation);
    assertEquals(expected(byCreation.keySet(), false), byCreation);
  }

  @ParameterizedTest
  @ValueSource(strings = {"frames", "custom", "partial"})
  void staticTargetAcceptsTheClockOfItsHistoryFilter(String route) throws Exception {
    try (var allocator = new RootAllocator();
        var customers = table(allocator, Map.of("cid", longs(0, 1, 2, 3), "age", longs(40, 41, 42, 43)), Set.of());
        var orders = table(allocator, Map.of("oid", index(ORDERS.length),
            "cid", column(ORDERS, 0), "placed", column(ORDERS, 1)), Set.of("placed"));
        var source = route.equals("frames") ? null : new GeneratedCasesTest.TablesSource(
            Map.of("customers", customers, "orders", orders), route.equals("partial"))) {
      Schema schema = source == null ? Schema.fromData(Map.of("customers", customers, "orders", orders))
          : Schema.fromSource(source);
      schema = schema.withPrimaryKey("customers", "cid").withPrimaryKey("orders", "oid")
          .withTimeColumn("orders", "placed")
          .withRelationships(List.of(new Relationship("orders", "cid", "customers", "cid")));
      PredictiveQuery query = PredictiveQuery.parse("PREDICT customers.age FOR EACH customers.cid "
          + "WHERE COUNT(orders.*, -INF, 0, days) > 0");
      // Only customer 1 has an order before ANCHOR (day -5). The other
      // customers' future orders cannot qualify them for this static label.
      assertEquals(Map.of(1L, 41L), labels(query, schema));
    }
  }

  /**
   * Each forecast part keeps the date its query names, through a snapshot of the request and of
   * the part.
   *
   * <p>Assumptions: the query names {@code products.created}, the products' own date.
   */
  @Test
  void forecastPartsKeepTheChosenClock() throws Exception {
    String query = on(QUERY, "products.created").replace(" FOR EACH", " FORECAST 2 TIMEFRAMES FOR EACH");
    Request request = PredictiveQuery.parse(query)
        .materialize(schema(true), MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(0L).anchorTime(ANCHOR.plusDays(90)).contextAnchorTime(ANCHOR).build());
    var snapshot = new java.io.ByteArrayOutputStream();
    request.writeTo(snapshot);
    request = Request.readFrom(new java.io.ByteArrayInputStream(snapshot.toByteArray()));
    List<Request> parts = request.parts().orElseThrow();
    assertEquals(2, parts.size());
    assertEquals(request.payloads(), parts.stream().flatMap(part -> part.payloads().stream()).toList());
    for (Request part : parts) {
      assertEquals("regression", ((Map<?, ?>) ((Map<?, ?>) com.nvidia.sdm.internal.Json.read(
          part.payloads().get(0).getBytes(java.nio.charset.StandardCharsets.UTF_8))).get("task")).get("kind"));
      assertEquals("customers", part.entityTable());
      assertTrue(part.targetMovesWithTime());
      var saved = new java.io.ByteArrayOutputStream();
      part.writeTo(saved);
      Request restored = Request.readFrom(new java.io.ByteArrayInputStream(saved.toByteArray()));
      assertEquals(part.payloads(), restored.payloads());
      assertEquals(part.problemType(), restored.problemType());
      assertEquals(part.targetMovesWithTime(), restored.targetMovesWithTime());
    }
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
