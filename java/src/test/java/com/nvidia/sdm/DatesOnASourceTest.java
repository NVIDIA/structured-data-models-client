// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Dates on a source the engine cannot hold. A whole number of a time column read as {@code
 * YYYYMMDD} that names no date stops the run, naming the column, the format and the number. A date
 * past the times held, the years 1677 to 2262, leaves its row out: the run goes on and says how many
 * rows it left out. The cases of the core's {@code duckdb_provider.rs}, on the shop base of {@link
 * Shop}, in DuckDB and in a caller's own {@link Source} holding its rows.
 */
@SuppressWarnings("unchecked")
class DatesOnASourceTest {
  static final String QUERY = "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id";

  /** The shop base in DuckDB after {@code setup}. */
  static Connection shop(String... setup) throws Exception {
    Connection connection = Shop.open("duckdb");
    try (Statement sql = connection.createStatement()) {
      for (String statement : setup) sql.execute(statement);
    }
    return connection;
  }

  /** {@code QUERY} materialized for two users on {@code route}, the source over {@code connection}. */
  static Request materialize(String route, Connection connection) throws Exception {
    FromSourceOptions options = FromSourceOptions.builder().primaryKey("users", "user_id")
        .primaryKey("orders", "order_id").timeColumn("orders", "ts")
        .relationships(List.of(new Relationship("orders", "user_id", "users", "user_id"))).build();
    MaterializeOptions asked = MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
        .indices(List.of(0L, 1L)).build();
    if (route.equals("duckdb"))
      return PredictiveQuery.parse(QUERY).materialize(Schema.fromSource(DuckDbSource.of(connection), options), asked);
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("users", "orders")) tables.put(name, Readers.readTable(connection, name, allocator));
        try (GeneratedCasesTest.TablesSource source = new GeneratedCasesTest.TablesSource(tables)) {
          return PredictiveQuery.parse(QUERY).materialize(Schema.fromSource(source, options), asked);
        }
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /**
   * A whole number naming no date stops the run, naming the column, the format and the number.
   *
   * <p>Assumptions: orders' {@code ts} holds whole numbers written {@code YYYYMMDD}, declared their
   * time; order 3's is 20241399, month 13.
   */
  @ParameterizedTest
  @ValueSource(strings = {"duckdb", "custom"})
  void aNumberNamingNoDateStopsTheRun(String route) throws Exception {
    try (Connection connection = shop("CREATE OR REPLACE TABLE orders AS SELECT order_id, user_id, price, "
        + "CAST(strftime(ts, '%Y%m%d') AS BIGINT) AS ts FROM orders", "UPDATE orders SET ts = 20241399 WHERE order_id = 3")) {
      var refused = assertThrows(StructuredDataException.class, () -> materialize(route, connection));
      assertEquals("INVALID_REQUEST", refused.code());
      assertEquals(List.of("orders.ts", "YYYYMMDD", "20241399"), List.of(refused.details().get("column"),
          refused.details().get("format"), String.valueOf(refused.details().get("example"))));
      assertEquals("orders.ts holds 20241399, a whole number read as a date written YYYYMMDD, but it names no "
          + "date, so the run stopped. Correct the value, or leave it empty if the row has no date.",
          refused.getMessage());
    }
  }

  /**
   * A date past the times held leaves its row out: the run goes on, says once how many rows it left
   * out, and takes its default anchor from the dates held.
   *
   * <p>Assumptions: order 5 is moved to 3000-01-01 and order 6 to 1500-01-01; no anchor is given. The
   * latest date held is order 79's, 2024-07-07.
   */
  @ParameterizedTest
  @ValueSource(strings = {"duckdb", "custom"})
  void aDatePastTheTimesHeldLeavesItsRowOut(String route) throws Exception {
    try (Connection connection = shop("UPDATE orders SET ts = TIMESTAMP '3000-01-01' WHERE order_id = 5",
        "UPDATE orders SET ts = TIMESTAMP '1500-01-01' WHERE order_id = 6")) {
      List<Request> made = new ArrayList<>();
      List<String> said = AmbiguousLinksTest.warningsOf("TIME_VALUES_UNREAD",
          () -> made.add(materialize(route, connection)));
      assertEquals(List.of("[TIME_VALUES_UNREAD] orders.ts holds a date outside the years 1677 to 2262 in 2 "
          + "row(s) of orders. The engine cannot hold such a date, so it left those rows out of this run and "
          + "carried on. Correct those dates to use the rows."),
          said.stream().map(line -> line.substring(line.indexOf("[TIME_VALUES_UNREAD]"))).toList());
      var payload = (Map<String, Object>) Json.read(made.get(0).payloads().get(0).getBytes(StandardCharsets.UTF_8));
      var table = (Map<String, Object>) ((Map<String, Object>) payload.get("predict")).get("instance_table");
      int at = ((List<String>) table.get("columns")).indexOf("__kumo_anchor_time");
      Set<String> anchors = new HashSet<>();
      for (List<Object> row : (List<List<Object>>) table.get("rows")) anchors.add(row.get(at).toString().substring(0, 10));
      assertEquals(Set.of("2024-07-07"), anchors);
    }
  }
}
