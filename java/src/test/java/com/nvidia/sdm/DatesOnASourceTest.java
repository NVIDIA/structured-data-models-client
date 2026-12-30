// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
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
    return materialize(route, connection, false, MaterializeOptions.builder().indices(List.of(0L, 1L)));
  }

  /**
   * {@code QUERY} materialized on {@code route} as {@code asked} says, the orders timed by ts and,
   * where {@code usersTimed}, the users by joined: in DuckDB, in a caller's own {@link Source}
   * holding the rows ({@code custom}), or in memory ({@code frames}).
   */
  static Request materialize(String route, Connection connection, boolean usersTimed,
      MaterializeOptions.Builder asked) throws Exception {
    FromSourceOptions.Builder options = FromSourceOptions.builder().primaryKey("users", "user_id")
        .primaryKey("orders", "order_id").timeColumn("orders", "ts")
        .relationships(List.of(new Relationship("orders", "user_id", "users", "user_id")));
    if (usersTimed) options.timeColumn("users", "joined");
    asked.model(SdmClient.KUMO_RELATIONAL);
    if (route.equals("duckdb"))
      return PredictiveQuery.parse(QUERY).materialize(Schema.fromSource(DuckDbSource.of(connection), options.build()),
          asked.build());
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("users", "orders")) tables.put(name, Readers.readTable(connection, name, allocator));
        if (route.equals("frames")) {
          Schema schema = Schema.fromData(tables).withPrimaryKey("users", "user_id").withPrimaryKey("orders", "order_id")
              .withTimeColumn("orders", "ts")
              .withRelationships(List.of(new Relationship("orders", "user_id", "users", "user_id")));
          if (usersTimed) schema = schema.withTimeColumn("users", "joined");
          return PredictiveQuery.parse(QUERY).materialize(schema, asked.build());
        }
        try (GeneratedCasesTest.TablesSource source = new GeneratedCasesTest.TablesSource(tables)) {
          return PredictiveQuery.parse(QUERY).materialize(Schema.fromSource(source, options.build()), asked.build());
        }
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** The users joined on 2022-06-01, user 3 on 9999-01-01. */
  static final String[] FAR_JOINED = {"ALTER TABLE users ADD COLUMN joined TIMESTAMP",
      "UPDATE users SET joined = TIMESTAMP '2022-06-01'",
      "UPDATE users SET joined = TIMESTAMP '9999-01-01' WHERE user_id = 3"};
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  /** The far-date warning of the users' own time column. */
  static final String FAR_USER = "[TIME_VALUES_UNREAD] users.joined holds a date outside the years 1677 to 2262 in 1 "
      + "row(s) of users. The engine cannot hold such a date, so it left those rows out of this run and carried on. "
      + "Correct those dates to use the rows.";

  /**
   * A user asked for whose own date is too far to hold is refused as in-memory data refuse it: a row
   * with no usable time, with no reason. A source also says the row left out.
   *
   * <p>Assumptions: users are timed by joined; user 3 joined on 9999-01-01 and alone is asked for, at
   * 2024-03-01. Hand count: 1 of the 8 users holds a far date.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "custom"})
  void aFarDateOfAnAskedEntityIsRefusedAsInMemory(String route) throws Exception {
    try (Connection connection = shop(FAR_JOINED)) {
      List<StructuredDataException> refused = new ArrayList<>();
      List<String> said = AmbiguousLinksTest.warningsOf("TIME_VALUES_UNREAD", () -> refused.add(assertThrows(
          StructuredDataException.class, () -> materialize(route, connection, true,
              MaterializeOptions.builder().indices(List.of(3L)).anchorTime(ANCHOR)))));
      StructuredDataException error = refused.get(0);
      assertEquals("INVALID_REQUEST", error.code(), error.getMessage());
      assertTrue(error.getMessage().contains("Rows for [3] had no usable time"), error.getMessage());
      assertEquals(Optional.empty(), error.reason(), error.getMessage());
      if (!route.equals("frames"))
        assertEquals(List.of(FAR_USER), said.stream().map(line -> line.substring(line.indexOf("[TIME_VALUES_UNREAD]"))).toList());
    }
  }

  /**
   * A far date in the entity table's own time column leaves its row out and is said once; the users
   * asked for are answered.
   *
   * <p>Assumptions: as above, users 0 and 1 asked for. Hand count: 1 of the 8 users holds a far date.
   */
  @ParameterizedTest
  @ValueSource(strings = {"duckdb", "custom"})
  void aFarDateOfTheEntityTableIsLeftOutAndSaid(String route) throws Exception {
    try (Connection connection = shop(FAR_JOINED)) {
      List<Request> made = new ArrayList<>();
      List<String> said = AmbiguousLinksTest.warningsOf("TIME_VALUES_UNREAD", () -> made.add(materialize(route,
          connection, true, MaterializeOptions.builder().indices(List.of(0L, 1L)).anchorTime(ANCHOR))));
      assertEquals(2, made.get(0).predictRows());
      assertEquals(List.of(FAR_USER), said.stream().map(line -> line.substring(line.indexOf("[TIME_VALUES_UNREAD]"))).toList());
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
