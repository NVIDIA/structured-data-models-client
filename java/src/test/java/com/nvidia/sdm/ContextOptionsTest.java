// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The two context options, given through {@code MaterializeOptions.builder().option(...)}:
 * {@code context_step}, the step between context dates, and {@code context_sampling}, which keeps a
 * capped context evenly across its dates. The shops and hand counts of the core's {@code
 * context_options.rs}: users {@code 0..users} and orders {@code 0..orders}, order {@code i} of user
 * {@code i % users} on the first order's day plus {@code i} days.
 */
class ContextOptionsTest {
  /** Each user's orders in the 90 days after an anchor. */
  static final String QUARTER = "PREDICT COUNT(orders.*, 0, 90, days) FOR EACH users.user_id";

  /** Each user's orders in the 7 days after an anchor. */
  static final String WEEK = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id";

  /** The shop above in DuckDB: {@code users} users, {@code orders} orders from {@code first}. */
  static Connection shop(int users, int orders, String first) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE users AS SELECT i::BIGINT AS user_id FROM range(0, " + users + ") t(i)");
      sql.execute("CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % " + users + ")::BIGINT AS user_id, "
          + "TIMESTAMP '" + first + "' + to_days(i::INTEGER) AS ordered_at FROM range(0, " + orders + ") t(i)");
    }
    return connection;
  }

  /** 5 users and 213 orders from 2023-12-01 to 2024-06-30. */
  static Connection stepped() throws Exception {
    return shop(5, 213, "2023-12-01");
  }

  /** 600 users and 10 orders from 2024-02-05 to 2024-02-14. */
  static Connection crowded() throws Exception {
    return shop(600, 10, "2024-02-05");
  }

  /** The shop's schema on {@code route}: keyed, linked, the orders dated by ordered_at, the users undated. */
  static Schema described(String route, Connection connection) throws Exception {
    List<Relationship> links = List.of(new Relationship("orders", "user_id", "users", "user_id"));
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("users", "user_id").primaryKey("orders", "order_id").noTimeColumn("users")
          .timeColumn("orders", "ordered_at").relationships(links).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("users", "orders")) tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("users", "user_id").withPrimaryKey("orders", "order_id")
            .withoutTimeColumn("users").withTimeColumn("orders", "ordered_at").withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** {@code query} materialized for user 0 at {@code anchor}, each of {@code options} given by name. */
  static Request materialized(Schema schema, String query, LocalDateTime anchor, Map<String, Object> options) {
    MaterializeOptions.Builder builder = MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
        .indices(List.of(0L)).anchorTime(anchor);
    options.forEach(builder::option);
    return PredictiveQuery.parse(query).materialize(schema, builder.build());
  }

  /** How many context examples of {@code request}'s first call each day holds, newest first. */
  @SuppressWarnings("unchecked")
  static Map<String, Integer> perDay(Request request) throws Exception {
    Map<String, Object> context = (Map<String, Object>) GroupsAcrossTablesMoreTest.payload(request).get("context");
    Map<String, Integer> counted = new TreeMap<>(java.util.Comparator.reverseOrder());
    for (var row : PerValueEntitiesTest.rows((Map<String, Object>) context.get("instance_table"))) {
      counted.merge(row.get("__kumo_anchor_time").toString().substring(0, 10), 1, Integer::sum);
    }
    return counted;
  }

  /** {@code count} examples on each of {@code dates} days {@code step} days apart from {@code newest} back. */
  static Map<String, Integer> every(LocalDate newest, int step, int dates, int count) {
    Map<String, Integer> expected = new TreeMap<>(java.util.Comparator.reverseOrder());
    for (int k = 0; k < dates; k++) expected.put(newest.minusDays((long) k * step).toString(), count);
    return expected;
  }

  /**
   * A 7-day step takes context dates a week apart from the same newest date, the anchor less the
   * window, back to the orders' first day; without it, dates are one window apart.
   *
   * <p>Assumptions: the 5-user shop asked {@link #QUARTER} at 2024-07-01, so the newest date is
   * 2024-04-02, every user at every date. By hand: one window back, 2024-01-03, then 2023-10-05,
   * before the first order: 2 dates; a week back from 2024-04-02 down to 2023-12-05: 18 dates.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aSevenDayStepTakesDenserDates(String route) throws Exception {
    LocalDateTime july = LocalDateTime.of(2024, 7, 1, 0, 0);
    LocalDate newest = LocalDate.of(2024, 4, 2);
    try (Connection connection = stepped()) {
      Schema schema = described(route, connection);
      assertEquals(every(newest, 90, 2, 5), perDay(materialized(schema, QUARTER, july, Map.of())));
      assertEquals(every(newest, 7, 18, 5),
          perDay(materialized(schema, QUARTER, july, Map.of("context_step", Map.of("days", 7)))));
    }
  }

  /**
   * Past the cap, {@code across_dates} keeps the examples evenly over the context dates; the newest
   * first, by default, keeps the newest dates whole.
   *
   * <p>Assumptions: the 600-user shop asked {@link #WEEK} at 2024-03-01: dates 2024-02-23, 02-16 and
   * 02-09, 1,800 examples, the default context capped at 1,000. By hand: newest first keeps 600,
   * 400 and none; across the dates 334, 333 and 333.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void acrossDatesKeepsExamplesEvenlyOverTheDates(String route) throws Exception {
    LocalDateTime march = LocalDateTime.of(2024, 3, 1, 0, 0);
    try (Connection connection = crowded()) {
      Schema schema = described(route, connection);
      Map<String, Integer> newest = new TreeMap<>(java.util.Comparator.reverseOrder());
      newest.put("2024-02-23", 600);
      newest.put("2024-02-16", 400);
      assertEquals(newest, perDay(materialized(schema, WEEK, march, Map.of())));
      Map<String, Integer> even = new TreeMap<>(java.util.Comparator.reverseOrder());
      even.put("2024-02-23", 334);
      even.put("2024-02-16", 333);
      even.put("2024-02-09", 333);
      assertEquals(even, perDay(materialized(schema, WEEK, march, Map.of("context_sampling", "across_dates"))));
    }
  }

  /**
   * A step that is no positive whole number of one unit, and a sampling other than {@code newest}
   * or {@code across_dates}, are refused before anything is read, naming the option and why.
   *
   * <p>Assumptions: the 5-user shop asked {@link #QUARTER} at 2024-07-01.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void anOptionThatIsNoStepOrSamplingIsRefused(String route) throws Exception {
    LocalDateTime july = LocalDateTime.of(2024, 7, 1, 0, 0);
    List<Object[]> cases = new ArrayList<>();
    cases.add(new Object[] {"context_step", Map.of("days", 0), "not_positive"});
    cases.add(new Object[] {"context_step", Map.of("weeks", -1), "not_positive"});
    cases.add(new Object[] {"context_step", Map.of("days", "7"), "not_a_length"});
    cases.add(new Object[] {"context_step", Map.of("fortnights", 1), "not_a_length"});
    cases.add(new Object[] {"context_step", "7 days", "not_a_length"});
    cases.add(new Object[] {"context_sampling", "oldest", "not_a_sampling"});
    cases.add(new Object[] {"context_sampling", "Across_Dates", "not_a_sampling"});
    try (Connection connection = stepped()) {
      Schema schema = described(route, connection);
      for (Object[] each : cases) {
        String field = (String) each[0];
        StructuredDataException refused = assertThrows(StructuredDataException.class,
            () -> materialized(schema, QUARTER, july, Map.of(field, each[1])), field + " " + each[1]);
        assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
        assertEquals(field, refused.details().get("field"), refused.getMessage());
        assertEquals(each[2], refused.details().get("reason"), refused.getMessage());
      }
    }
  }
}
