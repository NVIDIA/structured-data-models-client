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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A group across tables with a forecast, an assumption and {@code ON}, in memory and on DuckDB: the
 * cases of the core's {@code group_across_tables_more.rs} on the shop of {@link
 * GroupsAcrossTablesTest}. Every query is asked a month after the prediction date, at 2024-03-31, so
 * the context holds the labels at 2024-03-01. The dated shop adds the day each sale was paid (two
 * days after it was sold, but sale 2, sold 2024-02-10, paid 2024-03-06), the day each promotion
 * started (2023-11-22) and the returns of sales 3 and 5.
 */
@SuppressWarnings("unchecked")
class GroupsAcrossTablesMoreTest {
  static final LocalDateTime A_MONTH_LATER = LocalDateTime.of(2024, 3, 31, 0, 0);
  static final String GROUP = "(customers.gender, promotions.promotion_id)";
  static final String FORECAST = "PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES FOR EACH " + GROUP;

  /** The shop of {@link GroupsAcrossTablesTest} in DuckDB, dated as above. */
  static Connection datedShop() throws Exception {
    Connection connection = GroupsAcrossTablesTest.shop(false);
    String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
    try (Statement sql = connection.createStatement()) {
      sql.execute("ALTER TABLE sales ADD COLUMN paid_at TIMESTAMP");
      int[] paid = {-98, 5, -8, -3, 12};
      for (int sale = 1; sale <= 5; sale++)
        sql.execute("UPDATE sales SET paid_at = " + day.formatted(paid[sale - 1]) + " WHERE sale_id = " + sale);
      sql.execute("ALTER TABLE promotions ADD COLUMN starts TIMESTAMP");
      sql.execute("UPDATE promotions SET starts = " + day.formatted(-100));
      sql.execute("CREATE TABLE returns AS SELECT return_id::BIGINT return_id, sale_id::BIGINT sale_id, "
          + "TIMESTAMP '2024-03-01' + to_days(d::INTEGER) returned_at FROM (VALUES (1, 3, 25), (2, 5, 20)) "
          + "t(return_id, sale_id, d)");
    }
    return connection;
  }

  /** The dated shop's schema on {@code route}: sales timed by sold_at then paid_at. */
  static Schema dated(String route, Connection connection) throws Exception {
    List<Relationship> links = new ArrayList<>(GroupsAcrossTablesTest.LINKS);
    links.add(new Relationship("returns", "sale_id", "sales", "sale_id"));
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("customers", "customer_id").primaryKey("promotions", "promotion_id")
          .primaryKey("sales", "sale_id").primaryKey("returns", "return_id").noTimeColumn("customers")
          .timeColumns("sales", "sold_at", "paid_at").timeColumn("promotions", "starts")
          .timeColumn("returns", "returned_at").relationships(links).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("customers", "promotions", "sales", "returns"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("customers", "customer_id")
            .withPrimaryKey("promotions", "promotion_id").withPrimaryKey("sales", "sale_id")
            .withPrimaryKey("returns", "return_id").withoutTimeColumn("customers")
            .withTimeColumns("sales", "sold_at", "paid_at").withTimeColumn("promotions", "starts")
            .withTimeColumn("returns", "returned_at").withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static MaterializeOptions.Builder bothGroups() {
    return MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(GroupsAcrossTablesTest.BOTH)
        .anchorTime(A_MONTH_LATER);
  }

  /** A materialized request's payload. */
  static Map<String, Object> payload(Request request) throws Exception {
    return (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
  }

  /** The payload's {@code half}'s related table whose name starts with {@code prefix}. */
  static List<Map<String, Object>> related(Map<String, Object> payload, String half, String prefix) {
    var tables = (Map<String, Object>) ((Map<String, Object>) payload.get(half)).get("related_tables");
    String name = tables.keySet().stream().filter(t -> t.startsWith(prefix)).findFirst()
        .orElseThrow(() -> new AssertionError("no table " + prefix + " in " + tables.keySet()));
    return PerValueEntitiesTest.rows((Map<String, Object>) tables.get(name));
  }

  /** Each example of the payload's {@code half}: its instance, group as its parts' values ("F 1"), day and label. */
  record Example(Object instance, String group, String day, Double label) {}

  /** Each group the payload's {@code half} sends, by its example and key: its parts' values ("F 1"). */
  static Map<List<Object>, String> shownGroups(Map<String, Object> payload, String half) {
    Map<List<Object>, String> groups = new LinkedHashMap<>();
    for (var row : related(payload, half, "__kumo_groups_")) {
      Object key = row.entrySet().stream()
          .filter(e -> !e.getKey().equals("instance_id") && !e.getKey().startsWith("__kumo_group_"))
          .findFirst().orElseThrow().getValue();
      groups.put(List.of(row.get("instance_id"), key), String.join(" ", row.entrySet().stream()
          .filter(e -> e.getKey().startsWith("__kumo_group_")).map(e -> String.valueOf(e.getValue())).toList()));
    }
    return groups;
  }

  static List<Example> examples(Map<String, Object> payload, String half) {
    Map<List<Object>, String> groups = shownGroups(payload, half);
    List<Example> out = new ArrayList<>();
    for (var row : PerValueEntitiesTest.rows((Map<String, Object>) ((Map<String, Object>) payload.get(half))
        .get("instance_table"))) {
      Object target = row.get("TARGET");
      out.add(new Example(row.get("instance_id"),
          groups.get(List.of(row.get("instance_id"), row.get("__kumo_entity_ref_0"))),
          row.get("__kumo_anchor_time").toString().substring(0, 10),
          target == null ? null : ((Number) target).doubleValue()));
    }
    return out;
  }

  /** The context examples as "group day label", sorted. */
  static List<String> labels(Map<String, Object> payload) {
    return examples(payload, "context").stream().map(e -> e.group() + " " + e.day() + " " + e.label()).sorted()
        .toList();
  }

  /**
   * Each step of a forecast of three labels each group by its own sales in that step's window.
   *
   * <p>Assumptions: by hand, from (F, 1)'s sales 3 (40, 2024-02-20) and 5 (160, 2024-03-11): step 1
   * gives 0, 0, 40 and 160 at 2023-12-02, 2024-01-01, 2024-01-31 and 2024-03-01, and (M, 2), whose
   * first sale is 2024-02-10, 0 at 2024-03-01 only; step 2 gives 0, 40 and 160 at the first three
   * dates; step 3 gives 40 and 160 at the first two.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void eachStepOfAForecastLabelsEachGroupByItsOwnWindow(String route) throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false)) {
      Request request = PredictiveQuery.parse(FORECAST)
          .materialize(GroupsAcrossTablesTest.described(route, connection, false), bothGroups().build());
      List<List<String>> steps = new ArrayList<>();
      for (Request step : request.parts().orElseThrow()) steps.add(labels(payload(step)));
      assertEquals(List.of(
          List.of("F 1 2023-12-02 0.0", "F 1 2024-01-01 0.0", "F 1 2024-01-31 40.0", "F 1 2024-03-01 160.0",
              "M 2 2024-03-01 0.0"),
          List.of("F 1 2023-12-02 0.0", "F 1 2024-01-01 40.0", "F 1 2024-01-31 160.0"),
          List.of("F 1 2023-12-02 40.0", "F 1 2024-01-01 160.0")), steps);
    }
  }

  /**
   * A forecast for groups across tables says once how many groups it predicts for, in one model call
   * a step; past {@code maxGroups} it is refused as too many combinations, the limit counting the
   * groups, not the calls.
   *
   * <p>Assumptions: both groups asked over 3 steps; no limit given, so 10,000; then {@code
   * maxGroups(1)}.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aForecastForGroupsSaysItsCallsAndIsLimitedByItsGroups(String route) throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false)) {
      Schema schema = GroupsAcrossTablesTest.described(route, connection, false);
      var said = AmbiguousLinksTest.warningsOf("GROUP_CALLS",
          () -> PredictiveQuery.parse(FORECAST).materialize(schema, bothGroups().build()));
      assertEquals(List.of("[GROUP_CALLS] You are predicting for each value of " + GROUP + ". This request "
          + "predicts for 2 of these groups in 3 model calls; the limit is 10,000."),
          said.stream().map(line -> line.substring(line.indexOf("[GROUP_CALLS]"))).toList());
      var refused = assertThrows(StructuredDataException.class,
          () -> PredictiveQuery.parse(FORECAST).materialize(schema, bothGroups().maxGroups(1).build()));
      assertEquals(Optional.of("too_many_combinations"), refused.reason(), refused.getMessage());
      assertEquals(List.of(GROUP, 2L, 3L, 1L), List.of(refused.details().get("column"),
          ((Number) refused.details().get("groups")).longValue(), ((Number) refused.details().get("calls")).longValue(),
          ((Number) refused.details().get("limit")).longValue()));
    }
  }

  /**
   * An assumption keeps the past examples it holds for, and every group is still predicted: {@code
   * ASSUMING COUNT(sales.*, 0, 30, days) > 0} keeps the examples whose window holds a sale of their
   * group.
   *
   * <p>Assumptions: by hand, (F, 1)'s windows after 2024-01-31 and 2024-03-01 hold sales 3 (40) and
   * 5 (160); its earlier windows and (M, 2)'s one hold none.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void anAssumptionKeepsThePastExamplesItHoldsFor(String route) throws Exception {
    try (Connection connection = GroupsAcrossTablesTest.shop(false)) {
      Request request = PredictiveQuery.parse(GroupsAcrossTablesTest.GENDER_AND_PROMOTION
          + " ASSUMING COUNT(sales.*, 0, 30, days) > 0")
          .materialize(GroupsAcrossTablesTest.described(route, connection, false), bothGroups().build());
      Map<String, Object> payload = payload(request);
      assertEquals(List.of("F 1 2024-01-31 40.0", "F 1 2024-03-01 160.0"), labels(payload));
      assertEquals(List.of("F 1 2024-03-31", "M 2 2024-03-31"), examples(payload, "predict").stream()
          .map(e -> e.group() + " " + e.day()).sorted().toList());
    }
  }

  /**
   * {@code ON} the sales' later date counts the labels by the day paid: (M, 2)'s sale 2, sold
   * 2024-02-10 and paid 2024-03-06, labels its example at 2024-03-01. The groups keep their IDs, and
   * the input of that example holds sale 2 with its day paid blank, as it is after the example.
   *
   * <p>Assumptions: the dated shop; by hand by the day paid, (F, 1) 0 and 0 at 2023-12-02 and
   * 2024-01-01, 40 at 2024-01-31 (sale 3, paid 2024-02-22) and 160 at 2024-03-01 (sale 5, paid
   * 2024-03-13); (M, 2) 20 at 2024-03-01. Sale i's amount is unique, so it names the sale.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void onALaterDateCountsTheLabelsByItAndSendsNoLaterDay(String route) throws Exception {
    try (Connection connection = datedShop()) {
      Request request = PredictiveQuery.parse("PREDICT SUM(sales.amount, 0, 30, days ON sales.paid_at) FOR EACH "
          + GROUP).materialize(dated(route, connection), bothGroups().build());
      Map<String, Object> payload = payload(request);
      assertEquals(List.of("F 1 2023-12-02 0.0", "F 1 2024-01-01 0.0", "F 1 2024-01-31 40.0", "F 1 2024-03-01 160.0",
          "M 2 2024-03-01 20.0"), labels(payload));
      assertEquals(List.of("F 1", "M 2"), examples(payload, "predict").stream().map(Example::group).sorted().toList());
      Object example = examples(payload, "context").stream()
          .filter(e -> e.group().equals("M 2") && e.day().equals("2024-03-01")).findFirst().orElseThrow().instance();
      List<Object> paid = related(payload, "context", "sales").stream()
          .filter(row -> row.get("instance_id").equals(example) && ((Number) row.get("amount")).doubleValue() == 20.0)
          .map(row -> row.get("paid_at")).toList();
      assertEquals(1, paid.size(), paid::toString);
      assertNull(paid.get(0), paid::toString);
    }
  }

  /**
   * {@code ON} naming a date of the promotions a sale links to is refused, because the sales have
   * dates of their own; in memory the refusal names them.
   *
   * <p>Assumptions: the dated shop: promotions dated by their start, sales by the day sold and the
   * day paid.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void onALinkedDateIsRefusedWhereTheSummedRowsHaveTheirOwn(String route) throws Exception {
    try (Connection connection = datedShop()) {
      Schema schema = dated(route, connection);
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(
          "PREDICT SUM(sales.amount, 0, 30, days ON promotions.starts) FOR EACH " + GROUP)
          .materialize(schema, bothGroups().build()));
      assertEquals("PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE", refused.details().get("reason"), refused.getMessage());
      assertEquals(Optional.empty(), refused.reason(), refused.getMessage());
      if (route.equals("frames"))
        assertTrue(refused.getMessage().contains("Table sales has a date of its own, so its windows count by one of "
            + "its own dates: sales.sold_at, sales.paid_at."), refused.getMessage());
    }
  }

  /**
   * A forecast moves the window of an aggregation nested in its target's filter with each step: a
   * sale counts only where it was returned in the same step's window.
   *
   * <p>Assumptions: the dated shop; its sales have two dates, so the window names the day sold. By
   * hand: sale 3 (40, 2024-02-20) was returned on 2024-03-26, after every window it is in, so it
   * never counts; sale 5 (160, 2024-03-11) was returned on 2024-03-21, inside every window it is in:
   * 160 at 2024-03-01 in step 1, at 2024-01-31 in step 2 and at 2024-01-01 in step 3, and 0
   * elsewhere. Were the inner window left at days 0 to 30, steps 2 and 3 would give 0 there.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aForecastMovesTheWindowOfANestedFilterWithEachStep(String route) throws Exception {
    try (Connection connection = datedShop()) {
      Request request = PredictiveQuery.parse("PREDICT SUM(sales.amount WHERE COUNT(returns.*, 0, 30, days) > 0, "
          + "0, 30, days ON sales.sold_at) FORECAST 3 TIMEFRAMES FOR EACH " + GROUP)
          .materialize(dated(route, connection), bothGroups().build());
      List<List<String>> steps = new ArrayList<>();
      for (Request step : request.parts().orElseThrow()) steps.add(labels(payload(step)));
      assertEquals(List.of(
          List.of("F 1 2023-12-02 0.0", "F 1 2024-01-01 0.0", "F 1 2024-01-31 0.0", "F 1 2024-03-01 160.0",
              "M 2 2024-03-01 0.0"),
          List.of("F 1 2023-12-02 0.0", "F 1 2024-01-01 0.0", "F 1 2024-01-31 160.0"),
          List.of("F 1 2023-12-02 0.0", "F 1 2024-01-01 160.0")), steps);
    }
  }
}
