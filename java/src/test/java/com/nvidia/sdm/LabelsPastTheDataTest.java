// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Labels at an anchor after the data, or whose window ends after the data's latest time, are said as
 * materialize says such an anchor ({@code ANCHOR_AFTER_DATA}), in memory and on DuckDB. The shop and
 * hand counts of the core's {@code labels_past_the_data.rs}: stores 1 and 2; orders 0 to 9, order
 * {@code i} of store {@code i % 2 + 1}, ordered on 2024-03-01 plus {@code i} days, the latest on
 * 2024-03-10.
 */
class LabelsPastTheDataTest {
  /** Each store's orders in the 7 days after an anchor. */
  static final String ORDERS = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH stores.store_id";

  /** The latest order's day. */
  static final LocalDateTime LATEST = LocalDateTime.of(2024, 3, 10, 0, 0);

  /** The shop above, in DuckDB. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE stores AS SELECT i::BIGINT AS store_id FROM range(1, 3) t(i)");
      sql.execute("CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % 2 + 1)::BIGINT AS store_id, "
          + "TIMESTAMP '2024-03-01' + to_days(i::INTEGER) AS ordered_at FROM range(0, 10) t(i)");
    }
    return connection;
  }

  /** The shop's schema on {@code route}: keyed, linked, the orders dated by ordered_at, the stores undated. */
  static Schema described(String route, Connection connection) throws Exception {
    List<Relationship> links = List.of(new Relationship("orders", "store_id", "stores", "store_id"));
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("stores", "store_id").primaryKey("orders", "order_id").noTimeColumn("stores")
          .timeColumn("orders", "ordered_at").relationships(links).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("stores", "orders")) tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("stores", "store_id").withPrimaryKey("orders", "order_id")
            .withoutTimeColumn("stores").withTimeColumn("orders", "ordered_at").withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** {@link #ORDERS}' labels on {@code schema} at {@code anchor}, and the {@code ANCHOR_AFTER_DATA} warnings said. */
  record Labelled(Map<Object, Double> labels, List<String> said) {}

  static Labelled labelled(Schema schema, LocalDateTime anchor) throws Exception {
    List<Map<Object, Double>> got = new ArrayList<>();
    var said = AmbiguousLinksTest.warningsOf("ANCHOR_AFTER_DATA", () -> got.add(
        CompositePathsTest.labels(schema, ORDERS, LabelsOptions.builder(100).anchorTime(anchor).build())));
    return new Labelled(got.get(0),
        said.stream().map(line -> line.substring(line.indexOf("[ANCHOR_AFTER_DATA]"))).toList());
  }

  /** The warning of labels whose window from {@code anchor} ends at {@code end}, after the latest order. */
  static String windowAfterData(String anchor, String end) {
    return "[ANCHOR_AFTER_DATA] Labels at anchor timestamp '" + anchor + "' read a window that ends at '" + end
        + "', after the latest timestamp '2024-03-10T00:00:00' in the data. They count only the data up to then. "
        + "Please make sure this is intended.";
  }

  /**
   * Labels at an anchor more than a day after the data's latest time count nothing and say the
   * anchor is after the data, naming the anchor and the latest time, as materialize names them.
   *
   * <p>Assumptions: labelled at 2024-04-01; by hand, no order falls in the 7 days after it, so both
   * stores count 0.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void labelsAfterTheDataSayTheAnchorIsAfterIt(String route) throws Exception {
    try (Connection connection = shop()) {
      Labelled april = labelled(described(route, connection), LocalDateTime.of(2024, 4, 1, 0, 0));
      assertEquals(Map.of(1L, 0.0, 2L, 0.0), april.labels());
      assertEquals(List.of("[ANCHOR_AFTER_DATA] Anchor timestamp '2024-04-01T00:00:00' is after the latest timestamp "
          + "'2024-03-10T00:00:00' in the data. Please make sure this is intended."), april.said());
    }
  }

  /**
   * Labels whose window ends after the data's latest time count only the orders up to it and say
   * so, naming the anchor, the window's end and the latest time; also at an anchor less than a day
   * after the latest time, which materialize does not hold to be after the data.
   *
   * <p>Assumptions: by hand, at 2024-03-07 the window to 2024-03-14 holds orders 7, 8 and 9: store
   * 1 (order 8) counts 1 and store 2 (orders 7 and 9) 2; at 2024-03-10 12:00, none.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void labelsWhoseWindowEndsAfterTheDataSaySo(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection);
      Labelled march7 = labelled(schema, LocalDateTime.of(2024, 3, 7, 0, 0));
      assertEquals(Map.of(1L, 1.0, 2L, 2.0), march7.labels());
      assertEquals(List.of(windowAfterData("2024-03-07T00:00:00", "2024-03-14T00:00:00")), march7.said());
      Labelled halfPast = labelled(schema, LATEST.plusHours(12));
      assertEquals(Map.of(1L, 0.0, 2L, 0.0), halfPast.labels());
      assertEquals(List.of(windowAfterData("2024-03-10T12:00:00", "2024-03-17T12:00:00")), halfPast.said());
    }
  }

  /**
   * Labels whose window ends at the data's latest time say nothing of it.
   *
   * <p>Assumptions: labelled at 2024-03-03, the window ending on 2024-03-10, the latest order's day;
   * by hand, orders 3 to 9 fall in it, so store 1 (orders 4, 6 and 8) counts 3 and store 2 (orders
   * 3, 5, 7 and 9) 4.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void labelsWhoseWindowEndsAtTheLatestTimeSayNothing(String route) throws Exception {
    try (Connection connection = shop()) {
      Labelled march3 = labelled(described(route, connection), LocalDateTime.of(2024, 3, 3, 0, 0));
      assertEquals(Map.of(1L, 3.0, 2L, 4.0), march3.labels());
      assertEquals(List.of(), march3.said());
    }
  }
}
