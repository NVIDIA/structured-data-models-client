// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A date outside the years 1677 to 2262 in a table's time column reads as an empty date on every
 * route: in memory, on DuckDB, and on a source of the caller's own that reads by scans or answers
 * every read itself. A far first date leaves its row out, also where a window counts by a later date
 * or a path walks through the row. A far later date is empty on its row, which stays. The shop and
 * hand counts of the core's {@code far_time_columns.rs}: stores 1 and 2, and their orders:
 *
 * <pre>
 * order  store  ordered_at  shipped_at
 * 0      1      2024-03-03  2024-03-05
 * 1      2      2024-03-04  2024-03-06
 * 2      1      2400-01-01  2024-03-10
 * 3      2      2024-03-05  2400-01-01
 * 4      1      2024-01-01  2024-01-02
 * 5      2      2024-01-02  2024-01-03
 * </pre>
 *
 * <p>Lines 0, 1 and 2, of orders 0, 2 and 1, made on 2024-03-06, 03-07 and 03-08; lines 3 and 4, of
 * orders 4 and 5, made on 2024-01-02 and 01-03.
 */
@SuppressWarnings("unchecked")
class FarTimeColumnsTest {
  /** Each store's orders shipped in the 30 days after an anchor. */
  static final String SHIPPED = "PREDICT COUNT(orders.store_id -> orders.*, 0, 30, days ON orders.shipped_at) "
      + "FOR EACH stores.store_id";

  /** Each store's orders placed in the 30 days after an anchor. */
  static final String ORDERED = "PREDICT COUNT(orders.store_id -> orders.*, 0, 30, days ON orders.ordered_at) "
      + "FOR EACH stores.store_id";

  /** Each store's lines made in the 30 days after an anchor, through their orders. */
  static final String THROUGH = "PREDICT COUNT(orders.store_id -> orders.order_id -> lines.order_id -> lines.*, "
      + "0, 30, days) FOR EACH stores.store_id";

  static final LocalDateTime MARCH = LocalDateTime.of(2024, 3, 1, 0, 0);
  static final LocalDateTime APRIL = LocalDateTime.of(2024, 4, 1, 0, 0);

  /** What a run says of the far ship date it reads as empty. */
  static final String EMPTIED = "[TIME_VALUES_UNREAD] orders.shipped_at holds a date outside the years 1677 to "
      + "2262 in 1 row(s) of orders. The engine cannot hold such a date, so it read those dates as empty and kept "
      + "the rows. Correct those dates to use them.";

  /** A step on the shop's schema. */
  interface OnSchema<T> {
    T apply(Schema schema) throws Exception;
  }

  /** The shop above, in DuckDB; with its lines where {@code lines}. */
  static Connection shop(boolean lines) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE stores AS SELECT i::BIGINT AS store_id FROM range(1, 3) t(i)");
      sql.execute("CREATE TABLE orders AS SELECT * FROM (VALUES (0::BIGINT, 1::BIGINT, TIMESTAMP '2024-03-03', "
          + "TIMESTAMP '2024-03-05'), (1, 2, TIMESTAMP '2024-03-04', TIMESTAMP '2024-03-06'), (2, 1, "
          + "TIMESTAMP '2400-01-01', TIMESTAMP '2024-03-10'), (3, 2, TIMESTAMP '2024-03-05', TIMESTAMP '2400-01-01'), "
          + "(4, 1, TIMESTAMP '2024-01-01', TIMESTAMP '2024-01-02'), (5, 2, TIMESTAMP '2024-01-02', "
          + "TIMESTAMP '2024-01-03')) t(order_id, store_id, ordered_at, shipped_at)");
      if (lines) sql.execute("CREATE TABLE lines AS SELECT * FROM (VALUES (0::BIGINT, 0::BIGINT, "
          + "TIMESTAMP '2024-03-06'), (1, 2, TIMESTAMP '2024-03-07'), (2, 1, TIMESTAMP '2024-03-08'), "
          + "(3, 4, TIMESTAMP '2024-01-02'), (4, 5, TIMESTAMP '2024-01-03')) t(line_id, order_id, made_at)");
    }
    return connection;
  }

  /** Each order's store; and each line's order, where {@code lines}. */
  static List<Relationship> links(boolean lines) {
    List<Relationship> links = new ArrayList<>(List.of(new Relationship("orders", "store_id", "stores", "store_id")));
    if (lines) links.add(new Relationship("lines", "order_id", "orders", "order_id"));
    return links;
  }

  /** The shop's keys, dates and links on {@code source}: orders dated by ordered_at, then shipped_at. */
  static Schema described(Source source, boolean lines) {
    FromSourceOptions.Builder options = FromSourceOptions.builder().primaryKey("stores", "store_id")
        .primaryKey("orders", "order_id").noTimeColumn("stores").timeColumns("orders", "ordered_at", "shipped_at")
        .relationships(links(lines));
    if (lines) options.primaryKey("lines", "line_id").timeColumn("lines", "made_at");
    return Schema.fromSource(source, options.build());
  }

  /** The shop's {@code tables} in memory, keyed, dated and linked as {@link #described} declares them. */
  static Schema inMemory(Map<String, Table> tables, boolean lines) {
    Schema schema = Schema.fromData(tables).withPrimaryKey("stores", "store_id").withPrimaryKey("orders", "order_id")
        .withoutTimeColumn("stores").withTimeColumns("orders", "ordered_at", "shipped_at");
    if (lines) schema = schema.withPrimaryKey("lines", "line_id").withTimeColumn("lines", "made_at");
    return schema.withRelationships(links(lines));
  }

  /**
   * {@code step} on the shop's schema on {@code route}: in memory ({@code frames}), on DuckDB, or on
   * a source of the caller's own reading by scans ({@code scans}) or answering every read itself
   * ({@code pushed}). The lines are in the shop where {@code lines}.
   */
  static <T> T on(String route, boolean lines, OnSchema<T> step) throws Exception {
    try (Connection connection = shop(lines)) {
      if (route.equals("duckdb")) return step.apply(described(DuckDbSource.of(connection), lines));
      try (RootAllocator allocator = new RootAllocator()) {
        Map<String, Table> tables = new LinkedHashMap<>();
        try {
          for (String name : lines ? List.of("stores", "orders", "lines") : List.of("stores", "orders"))
            tables.put(name, Readers.readTable(connection, name, allocator));
          if (route.equals("frames")) return step.apply(inMemory(tables, lines));
          Source source = route.equals("scans") ? new GeneratedCasesTest.TablesSource(tables)
              : new GroupingSourceTest.FullSource(tables, false, true);
          try {
            return step.apply(described(source, lines));
          } finally {
            ((AutoCloseable) source).close();
          }
        } finally {
          tables.values().forEach(Table::close);
        }
      }
    }
  }

  /** The labels of {@code query} at 2024-03-01 on {@code route}: each store's count. */
  static Map<Object, Double> counted(String route, String query) throws Exception {
    LabelsOptions at = LabelsOptions.builder(100).maxIterations(1).anchorTime(MARCH).build();
    return on(route, query.contains("lines."), schema -> CompositePathsTest.labels(schema, query, at));
  }

  /**
   * The orders the model input holds for stores 1 and 2 at 2024-04-01 on {@code route}, each as its
   * (ordered_at, shipped_at), by ordered_at; and what the run said under {@code TIME_VALUES_UNREAD}.
   */
  static Map.Entry<List<List<Object>>, List<String>> sentOrders(String route) throws Exception {
    List<Request> made = new ArrayList<>();
    List<String> said = AmbiguousLinksTest.warningsOf("TIME_VALUES_UNREAD", () -> made.add(on(route, false,
        schema -> PredictiveQuery.parse(SHIPPED).materialize(schema, MaterializeOptions.builder()
            .model(SdmClient.KUMO_RELATIONAL).indices(List.of(1L, 2L)).anchorTime(APRIL).build()))));
    var payload = (Map<String, Object>) Json.read(made.get(0).payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var orders = (Map<String, Object>) ((Map<String, Object>) ((Map<String, Object>) payload.get("predict"))
        .get("related_tables")).get("orders");
    List<String> columns = (List<String>) orders.get("columns");
    List<List<Object>> sent = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) orders.get("rows"))
      sent.add(Arrays.asList(row.get(columns.indexOf("ordered_at")), row.get(columns.indexOf("shipped_at"))));
    sent.sort(Comparator.comparing(row -> String.valueOf(row.get(0))));
    return Map.entry(sent, said.stream().map(line -> line.substring(line.indexOf("[TIME_VALUES_UNREAD]"))).toList());
  }

  /**
   * A window counting by a later date counts neither a row whose later date is too far to hold nor a
   * row whose first date is.
   *
   * <p>Assumptions: by hand, shipped in the 30 days after 2024-03-01: order 0 of store 1 (03-05) and
   * order 1 of store 2 (03-06). Order 2 ships 03-10 but was placed in 2400, so its row is left out;
   * order 3's ship date, in 2400, reads as empty. Counting order 2 would make store 1 2.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "scans", "pushed"})
  void aWindowOnALaterDateCountsNoFarDate(String route) throws Exception {
    assertEquals(Map.of(1L, 1.0, 2L, 1.0), counted(route, SHIPPED));
  }

  /**
   * A window counting by the first date counts a row whose later date is too far to hold: the row
   * stays, and no refusal stops the run.
   *
   * <p>Assumptions: by hand, placed in the 30 days after 2024-03-01: order 0 of store 1 (03-03),
   * orders 1 (03-04) and 3 (03-05) of store 2. Order 2, placed in 2400, is left out. Leaving order 3
   * out would make store 2 1.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "scans", "pushed"})
  void aWindowOnTheFirstDateCountsARowWhoseLaterDateIsFar(String route) throws Exception {
    assertEquals(Map.of(1L, 1.0, 2L, 2.0), counted(route, ORDERED));
  }

  /**
   * A path through a row whose first date is too far to hold reaches nothing past it.
   *
   * <p>Assumptions: by hand, made in the 30 days after 2024-03-01: line 0 of order 0 (store 1), line
   * 1 of order 2 (store 1) and line 2 of order 1 (store 2). Order 2 was placed in 2400, so line 1 is
   * not reached. Reaching it would make store 1 2.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "scans", "pushed"})
  void aRowReachedThroughAFarFirstDateIsNotReached(String route) throws Exception {
    assertEquals(Map.of(1L, 1.0, 2L, 1.0), counted(route, THROUGH));
  }

  /**
   * The model input holds a far later date as empty on its row, which is sent; the row of a far
   * first date is not sent. The run says the emptied date once.
   *
   * <p>Assumptions: at 2024-04-01, every order but order 2 is placed by then, and each real ship date
   * is before it, so none is blanked for being late. Order 3's ship date is in 2400, order 2's
   * placing date too.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "scans", "pushed"})
  void theModelInputHoldsAFarLaterDateAsEmpty(String route) throws Exception {
    var sent = sentOrders(route);
    assertEquals(List.of(
        List.of("2024-01-01T00:00:00.000000Z", "2024-01-02T00:00:00.000000Z"),
        List.of("2024-01-02T00:00:00.000000Z", "2024-01-03T00:00:00.000000Z"),
        List.of("2024-03-03T00:00:00.000000Z", "2024-03-05T00:00:00.000000Z"),
        List.of("2024-03-04T00:00:00.000000Z", "2024-03-06T00:00:00.000000Z"),
        Arrays.asList("2024-03-05T00:00:00.000000Z", null)), sent.getKey());
    assertEquals(List.of(EMPTIED),
        sent.getValue().stream().filter(line -> line.contains("orders.shipped_at")).toList());
  }
}
