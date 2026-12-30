// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * A table's rows with no value in its first time column, on a source: counted when the source is
 * described with keys checked and counts such rows itself ({@code count_rows} with {@code is_null}),
 * held in the schema as Python holds {@code _null_time_rows}, and left out of every read, as
 * in-memory data leaves them out. The shop and hand counts are those of the
 * core's {@code undated_rows.rs}: stores 1 and 2; orders 0 to 9, order {@code i} of store {@code i %
 * 2 + 1}, ordered on 2024-03-01 plus {@code i} days and shipped a day later, but orders 3 and 6 hold
 * no day ordered and were shipped on 2024-03-05.
 */
class UndatedRowsOnASourceTest {
  /** Each store's orders shipped in the 7 days after an anchor. */
  static final String SHIPPED = "PREDICT COUNT(orders.store_id -> orders.*, 0, 7, days ON orders.shipped_at) "
      + "FOR EACH stores.store_id";

  /** The shop above, in DuckDB. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE stores AS SELECT i::BIGINT AS store_id FROM range(1, 3) t(i)");
      sql.execute("CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % 2 + 1)::BIGINT AS store_id, "
          + "CASE WHEN i IN (3, 6) THEN NULL ELSE TIMESTAMP '2024-03-01' + to_days(i::INTEGER) END AS ordered_at, "
          + "CASE WHEN i IN (3, 6) THEN TIMESTAMP '2024-03-05' ELSE TIMESTAMP '2024-03-02' + to_days(i::INTEGER) "
          + "END AS shipped_at FROM range(0, 10) t(i)");
    }
    return connection;
  }

  /** The shop's keys, link and dates on DuckDB, keys checked: orders dated by ordered_at, then shipped_at. */
  static Schema described(Connection connection) {
    return described(DuckDbSource.of(connection));
  }

  /** The shop's keys, link and dates on {@code source}, keys checked: orders dated by ordered_at, then shipped_at. */
  static Schema described(Source source) {
    return Schema.fromSource(source, FromSourceOptions.builder()
        .primaryKey("stores", "store_id").primaryKey("orders", "order_id").noTimeColumn("stores")
        .timeColumns("orders", "ordered_at", "shipped_at")
        .relationships(List.of(new Relationship("orders", "store_id", "stores", "store_id"))).build());
  }

  /** The table named {@code name} of {@code held}, a schema as written for the core. */
  @SuppressWarnings("unchecked")
  static Map<String, Object> heldTable(Map<String, Object> held, String name) {
    return ((List<Map<String, Object>>) held.get("tables")).stream()
        .filter(table -> name.equals(table.get("name"))).findFirst().orElseThrow();
  }

  /** The held form of {@link RelationalTest}'s in-memory shop, its orders said to hold {@code undated} rows with no date. */
  @SuppressWarnings("unchecked")
  static Map<String, Object> counted(long undated) {
    Map<String, Object> held = new LinkedHashMap<>(RelationalTest.fixture(true, true).toHeld());
    List<Object> tables = new ArrayList<>();
    for (Object each : (List<Object>) held.get("tables")) {
      Map<String, Object> table = new LinkedHashMap<>((Map<String, Object>) each);
      if (table.get("name").equals("orders")) table.put("null_time_rows", Map.of("t", "u64", "v", String.valueOf(undated)));
      tables.add(table);
    }
    held.put("tables", tables);
    return held;
  }

  /**
   * A table's count of rows with no date is read as held, written back as held, absent where none
   * was counted, and kept by a copy of the schema.
   *
   * <p>Assumptions: the held form of {@link RelationalTest}'s in-memory shop, its orders said to hold
   * 2 rows with no date and its users none counted.
   */
  @Test void aCountOfRowsWithNoDateIsWrittenAndReadBack() {
    Schema schema = Schema.held(counted(2), null);
    assertEquals(2L, schema.table("orders").nullTimeRowsOrNull());
    assertEquals(Map.of("t", "u64", "v", "2"), heldTable(schema.toHeld(), "orders").get("null_time_rows"));
    assertFalse(heldTable(schema.toHeld(), "users").containsKey("null_time_rows"));
    assertEquals(schema.toHeld(), Schema.held(schema.toHeld(), null).toHeld());
    assertEquals(2L, schema.withTimestampFormat("orders", "time", "%Y-%m-%d").table("orders").nullTimeRowsOrNull());
  }

  /**
   * A snapshot saved with no count of rows with no date, as one saved before they were counted,
   * still loads, and its tables run as not counted.
   *
   * <p>Assumptions: {@link RelationalTest}'s in-memory shop, which counts none.
   */
  @Test void aSnapshotSavedWithoutTheCountStillLoads() throws Exception {
    Schema original = RelationalTest.fixture(true, true);
    assertFalse(heldTable(original.toHeld(), "orders").containsKey("null_time_rows"));
    ByteArrayOutputStream saved = new ByteArrayOutputStream();
    original.writeTo(saved);
    Schema restored = Schema.readFrom(new ByteArrayInputStream(saved.toByteArray()));
    assertNull(restored.table("orders").nullTimeRowsOrNull());
    assertEquals(original.toHeld(), restored.toHeld());
  }

  /**
   * A snapshot keeps its tables' counts of rows with no date.
   *
   * <p>Assumptions: the held shop of {@link #aCountOfRowsWithNoDateIsWrittenAndReadBack}; the core
   * reads the count (the build after m10).
   */
  @Test void aSnapshotKeepsItsCountOfRowsWithNoDate() throws Exception {
    ByteArrayOutputStream saved = new ByteArrayOutputStream();
    Schema.held(counted(2), null).writeTo(saved);
    Schema restored = Schema.readFrom(new ByteArrayInputStream(saved.toByteArray()));
    assertEquals(2L, restored.table("orders").nullTimeRowsOrNull());
  }

  /**
   * With keys checked, the source's description counts the 2 orders with no day ordered, and a
   * window counting by their later date leaves them out, saying so in the words in-memory data use.
   *
   * <p>Assumptions: the shop above on DuckDB, keys checked; DuckDB counts rows with no value itself;
   * {@code ordered_at} is the orders' first time column, {@code shipped_at} their later one. By hand, the orders shipped in the 7 days after
   * 2024-03-02 are 1, 2, 4, 5 and 7: store 1 orders 2 and 4, so 2; store 2 orders 1, 5 and 7, so 3.
   * Orders 3 (store 2) and 6 (store 1), shipped on 2024-03-05 with no day ordered, would make 3 and
   * 4.
   */
  @Test void aWindowOnALaterDateLeavesOutRowsWithNoFirstDate() throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(connection);
      assertEquals(2L, schema.table("orders").nullTimeRowsOrNull());
      assertEquals(Map.of("t", "u64", "v", "2"), heldTable(schema.toHeld(), "orders").get("null_time_rows"));
      List<Map<Object, Double>> got = new ArrayList<>();
      var said = CompositeKeysTest.warnings(() -> got.add(CompositePathsTest.labels(schema, SHIPPED,
          LabelsOptions.builder(100).anchorTime(LocalDateTime.of(2024, 3, 2, 0, 0)).build())));
      assertEquals(Map.of(1L, 2.0, 2L, 3.0), got.get(0));
      assertTrue(said.stream().anyMatch(line -> line.contains("[FRAME_SCHEMA]")
          && line.contains("orders: 2 of 10 rows dropped (2 with no time)")), said::toString);
    }
  }

  /**
   * A source of the caller's own that cannot count rows with no value is sent no count of them; the
   * orders with no day ordered that a read meets are left out, uncounted, and the run says so once.
   *
   * <p>Assumptions: the shop above in {@link GeneratedCasesTest.TablesSource}, which declares no
   * count and no filter, keys checked; both stores asked at 2024-03-16, a week after the first
   * context date the shop's history allows, so the run reads the orders' own columns, their day
   * ordered among them.
   */
  @Test void aSourceThatCannotCountRowsWithNoDateLeavesThemOutUncounted() throws Exception {
    try (Connection connection = shop(); org.apache.arrow.memory.RootAllocator allocator =
        new org.apache.arrow.memory.RootAllocator(); GeneratedCasesTest.TablesSource source = uncountable(connection, allocator)) {
      Schema schema = described(source);
      assertNull(schema.table("orders").nullTimeRowsOrNull());
      var said = CompositeKeysTest.warnings(() -> PredictiveQuery.parse(SHIPPED).materialize(schema,
          MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(List.of(1L, 2L))
              .anchorTime(LocalDateTime.of(2024, 3, 16, 0, 0)).build()));
      assertEquals(1, said.stream().filter(line -> line.contains("[FRAME_SCHEMA]") && line.contains(UNCOUNTED))
          .count(), said::toString);
      assertTrue(source.requests.stream().noneMatch(request -> request.name().equals("count_rows")),
          source.requests::toString);
    }
  }

  /** What a run says of the orders with no day ordered on a source that cannot count them. */
  static final String UNCOUNTED = "orders: the rows with no ordered_at were left out and not counted, because the "
      + "source cannot count rows with no value. Such rows count for no entity.";

  /**
   * The shop's tables in {@link GeneratedCasesTest.TablesSource}, which declares no count and no
   * filter. The caller closes it, then {@code allocator}.
   */
  static GeneratedCasesTest.TablesSource uncountable(Connection connection,
      org.apache.arrow.memory.RootAllocator allocator) throws Exception {
    Map<String, org.apache.arrow.vector.table.Table> tables = new LinkedHashMap<>();
    try {
      for (String name : List.of("stores", "orders")) tables.put(name, Readers.readTable(connection, name, allocator));
      return new GeneratedCasesTest.TablesSource(tables);
    } finally {
      tables.values().forEach(org.apache.arrow.vector.table.Table::close);
    }
  }

  /** The shop's tables in memory, keyed, linked and dated as {@link #described(Source)} declares them. */
  static Schema inMemory(Connection connection) throws Exception {
    try (org.apache.arrow.memory.RootAllocator allocator = new org.apache.arrow.memory.RootAllocator()) {
      Map<String, org.apache.arrow.vector.table.Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("stores", "orders")) tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("stores", "store_id").withPrimaryKey("orders", "order_id")
            .withoutTimeColumn("stores").withTimeColumns("orders", "ordered_at", "shipped_at")
            .withRelationships(List.of(new Relationship("orders", "store_id", "stores", "store_id")));
      } finally {
        tables.values().forEach(org.apache.arrow.vector.table.Table::close);
      }
    }
  }

  /**
   * A window counting by a later date gives the same labels on a source that cannot count rows with
   * no value as on DuckDB and in memory: its orders with no day ordered are left out, uncounted, and
   * the run says so.
   *
   * <p>Assumptions: the shop above, keys checked; the hand counts of {@link
   * #aWindowOnALaterDateLeavesOutRowsWithNoFirstDate}: store 1 counts 2 and store 2 counts 3.
   */
  @Test void aWindowOnALaterDateGivesTheSameLabelsOnASourceThatCannotCount() throws Exception {
    LabelsOptions at = LabelsOptions.builder(100).anchorTime(LocalDateTime.of(2024, 3, 2, 0, 0)).build();
    try (Connection connection = shop(); org.apache.arrow.memory.RootAllocator allocator =
        new org.apache.arrow.memory.RootAllocator(); GeneratedCasesTest.TablesSource source = uncountable(connection, allocator)) {
      Map<Object, Double> byHand = Map.of(1L, 2.0, 2L, 3.0);
      List<Map<Object, Double>> got = new ArrayList<>();
      var said = CompositeKeysTest.warnings(() -> got.add(CompositePathsTest.labels(described(source), SHIPPED, at)));
      assertEquals(byHand, got.get(0));
      assertTrue(said.stream().anyMatch(line -> line.contains("[FRAME_SCHEMA]") && line.contains(UNCOUNTED)),
          said::toString);
      assertEquals(byHand, CompositePathsTest.labels(described(connection), SHIPPED, at));
      assertEquals(byHand, CompositePathsTest.labels(inMemory(connection), SHIPPED, at));
    }
  }
}
