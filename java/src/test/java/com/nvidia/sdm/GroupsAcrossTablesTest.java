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
import java.util.Optional;
import java.util.TreeMap;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A group across tables, the customer's sales by gender and promotion: {@code FOR EACH
 * (customers.gender, promotions.promotion_id)}, in memory and on DuckDB. A group is a combination
 * reached by at least one summed sale; its ID is a tuple in the order written, each part typed as
 * its column. The shop and its labels are those of the core's {@code group_across_tables.rs}; the
 * bridge of the promotions each sale had is there only where a query reads it, as there.
 *
 * <pre>
 * sale  customer (gender)  promotion  amount  day (from 2024-03-01)  bridge promotions
 * 1     1 (F)              1          10      -100 (2023-11-22)      1, 2
 * 2     2 (M)              2          20      -20  (2024-02-10)      2
 * 3     3 (F)              1          40      -10  (2024-02-20)      1, 2, 1
 * 4     1 (F)              none       80      -5   (2024-02-25)      none
 * 5     3 (F)              1          160     +10  (2024-03-11)      1
 * </pre>
 */
class GroupsAcrossTablesTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  static final String SPEND = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH ";
  static final String GENDER_AND_PROMOTION = SPEND + "(customers.gender, promotions.promotion_id)";
  static final String THROUGH_THE_BRIDGE = SPEND
      + "(customers.gender, sales.sale_id -> sale_promotions.sale_id -> sale_promotions.promotion_id)";
  static final List<Relationship> LINKS = List.of(
      new Relationship("sales", "customer_id", "customers", "customer_id"),
      new Relationship("sales", "promotion_id", "promotions", "promotion_id"));
  /** The bridge's links, beside {@link #LINKS}: with them, sales reach promotions by two routes. */
  static final List<Relationship> BRIDGE_LINKS = List.of(
      new Relationship("sale_promotions", "sale_id", "sales", "sale_id"),
      new Relationship("sale_promotions", "promotion_id", "promotions", "promotion_id"));
  static final List<List<Object>> BOTH = List.of(List.of("F", 1L), List.of("M", 2L));

  /** The shop above, in DuckDB, with the bridge of the promotions each sale had where {@code bridge}. */
  static Connection shop(boolean bridge) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE customers AS SELECT * FROM (VALUES (1::BIGINT, 'F'), (2, 'M'), (3, 'F')) "
          + "t(customer_id, gender)");
      sql.execute("CREATE TABLE promotions AS SELECT * FROM (VALUES (1::BIGINT, 'spring'), (2, 'summer')) "
          + "t(promotion_id, name)");
      sql.execute("CREATE TABLE sales (sale_id BIGINT, customer_id BIGINT, promotion_id BIGINT, amount DOUBLE, "
          + "sold_at TIMESTAMP)");
      sql.execute("INSERT INTO sales VALUES (1, 1, 1, 10.0, " + day.formatted(-100) + "), (2, 2, 2, 20.0, "
          + day.formatted(-20) + "), (3, 3, 1, 40.0, " + day.formatted(-10) + "), (4, 1, NULL, 80.0, "
          + day.formatted(-5) + "), (5, 3, 1, 160.0, " + day.formatted(10) + ")");
      if (bridge) sql.execute("CREATE TABLE sale_promotions AS SELECT * FROM (VALUES (1::BIGINT, 1::BIGINT, "
          + "1::BIGINT), (2, 1, 2), (3, 2, 2), (4, 3, 1), (5, 3, 2), (6, 3, 1), (7, 5, 1)) t(link_id, sale_id, promotion_id)");
    }
    return connection;
  }

  /** The shop's schema on {@code route}: keyed, linked, the sales dated by sold_at, nothing else dated. */
  static Schema described(String route, Connection connection, boolean bridge) throws Exception {
    List<String> names = new ArrayList<>(List.of("customers", "promotions", "sales"));
    List<Relationship> links = new ArrayList<>(LINKS);
    if (bridge) {
      names.add("sale_promotions");
      links.addAll(BRIDGE_LINKS);
    }
    if (route.equals("duckdb")) {
      FromSourceOptions.Builder options = FromSourceOptions.builder().primaryKey("customers", "customer_id")
          .primaryKey("promotions", "promotion_id").primaryKey("sales", "sale_id")
          .noTimeColumn("customers").noTimeColumn("promotions").timeColumn("sales", "sold_at").relationships(links);
      if (bridge) options.primaryKey("sale_promotions", "link_id").noTimeColumn("sale_promotions");
      return Schema.fromSource(DuckDbSource.of(connection), options.build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : names) tables.put(name, Readers.readTable(connection, name, allocator));
        Schema schema = Schema.fromData(tables).withPrimaryKey("customers", "customer_id")
            .withPrimaryKey("promotions", "promotion_id").withPrimaryKey("sales", "sale_id");
        if (bridge) schema = schema.withPrimaryKey("sale_promotions", "link_id");
        return schema.withTimeColumn("sales", "sold_at").withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** {@code query}'s labels at each of {@code days}, by day, then by group as text. */
  static Map<String, Map<String, Double>> labels(Schema schema, String query, String... days) throws Exception {
    Map<String, Map<String, Double>> out = new TreeMap<>();
    for (String day : days) {
      Map<String, Double> at = new TreeMap<>();
      CompositePathsTest.labels(schema, query, LabelsOptions.builder(10)
          .anchorTime(LocalDateTime.parse(day + "T00:00:00")).build())
          .forEach((group, label) -> at.put(group.toString(), label));
      out.put(day, at);
    }
    return out;
  }

  static MaterializeOptions.Builder relational(List<?> indices) {
    return MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(indices).anchorTime(ANCHOR);
  }

  /**
   * Each group is labelled by the sales it reaches, at each date, and is an example only once its
   * first sale exists; a sale with no promotion counts for no group.
   *
   * <p>Assumptions: by hand, (F, 1) reaches sales 1, 3 and 5: 0 at 2023-12-02 and 2024-01-01, 40 at
   * 2024-01-31 (sale 3) and 160 at 2024-03-01 (sale 5). (M, 2) reaches sale 2, on 2024-02-10, so it
   * is an example at 2024-03-01 only, labelled 0. Sale 4 (80), a female customer's with no
   * promotion, adds to no label.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void eachGroupIsLabelledByTheSalesItReaches(String route) throws Exception {
    try (Connection connection = shop(false)) {
      assertEquals(Map.of(
          "2023-12-02", Map.of("[F, 1]", 0.0),
          "2024-01-01", Map.of("[F, 1]", 0.0),
          "2024-01-31", Map.of("[F, 1]", 40.0),
          "2024-03-01", Map.of("[F, 1]", 160.0, "[M, 2]", 0.0)),
          labels(described(route, connection, false), GENDER_AND_PROMOTION,
              "2023-12-02", "2024-01-01", "2024-01-31", "2024-03-01"));
    }
  }

  /**
   * A sale reaching two groups through the bridge counts once in each, and once in a group it
   * reaches by two bridge rows.
   *
   * <p>Assumptions: by hand, sale 1 (10, 2023-11-22) had promotions 1 and 2; sale 3 (40,
   * 2024-02-20) promotion 1 twice and promotion 2. In the 30 days after 2024-01-31, sale 3 alone of a
   * female customer's: 40 in (F, 1) and in (F, 2). (M, 2)'s one sale is on 2024-02-10.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aSaleCountsOnceForEachGroupItReaches(String route) throws Exception {
    try (Connection connection = shop(true)) {
      assertEquals(Map.of(
          "2023-12-02", Map.of("[F, 1]", 0.0, "[F, 2]", 0.0),
          "2024-01-01", Map.of("[F, 1]", 0.0, "[F, 2]", 0.0),
          "2024-01-31", Map.of("[F, 1]", 40.0, "[F, 2]", 40.0)),
          labels(described(route, connection, true), THROUGH_THE_BRIDGE, "2023-12-02", "2024-01-01", "2024-01-31"));
    }
  }

  /**
   * A group is asked for and answered as a tuple in the order written, each part typed as its
   * column; the result's query names the group as written; the sale with no promotion is said to
   * reach no entity.
   *
   * <p>Assumptions: both groups asked at 2024-03-01; the model answers 1.5; sale 4 names no
   * promotion.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aGroupIsAskedForAndAnsweredAsATupleTypedAsItsParts(String route) throws Exception {
    try (Connection connection = shop(false);
        AccuracyReportTest.Endpoint endpoint = new AccuracyReportTest.Endpoint(payload -> 1.5);
        SdmClient client = endpoint.client()) {
      Schema schema = described(route, connection, false);
      List<Request> made = new ArrayList<>();
      var said = AmbiguousLinksTest.warningsOf("UNLINKED_ROWS",
          () -> made.add(PredictiveQuery.parse(GENDER_AND_PROMOTION).materialize(schema, relational(BOTH).build())));
      assertEquals(List.of("[UNLINKED_ROWS] sales.promotion_id: 1 row has no value. This row counts for no entity."),
          said.stream().map(line -> line.substring(line.indexOf("[UNLINKED_ROWS]"))).toList());
      var result = client.predict(made.get(0), SdmClient.KUMO_RELATIONAL);
      List<Object> ids = result.items().stream().map(item -> CompositePathsTest.id(item.id())).toList();
      assertEquals(BOTH, ids);
      assertEquals(List.of(String.class, Long.class), ((List<?>) ids.get(0)).stream().map(Object::getClass).toList());
      assertEquals("(customers.gender, promotions.promotion_id)",
          ((Map<?, ?>) result.metadata().get("query")).get("entity"));
    }
  }

  /**
   * A combination no sale reaches is refused as an unknown value, naming the group as written,
   * though each of its values is held.
   *
   * <p>Assumptions: (F, 2) asked beside (F, 1); no female customer's sale had promotion 2.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aCombinationNoSaleReachesIsRefusedAsUnknown(String route) throws Exception {
    try (Connection connection = shop(false)) {
      Schema schema = described(route, connection, false);
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(GENDER_AND_PROMOTION)
          .materialize(schema, relational(List.of(List.of("F", 1L), List.of("F", 2L))).build()));
      assertEquals(Optional.of("unknown_value"), refused.reason(), refused.getMessage());
      assertEquals("(customers.gender, promotions.promotion_id)", refused.details().get("column"));
    }
  }

  /**
   * {@code maxGroups} counts combinations: two asked past a limit of one are refused as too many
   * combinations, naming the group, the groups and the limit.
   *
   * <p>Assumptions: both groups asked, in memory.
   */
  @Test void maxGroupsCountsCombinations() throws Exception {
    try (Connection connection = shop(false)) {
      Schema schema = described("frames", connection, false);
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(GENDER_AND_PROMOTION)
          .materialize(schema, relational(BOTH).maxGroups(1).build()));
      assertEquals(Optional.of("too_many_combinations"), refused.reason(), refused.getMessage());
      assertEquals(List.of("(customers.gender, promotions.promotion_id)", 2L, 1L),
          List.of(refused.details().get("column"), ((Number) refused.details().get("groups")).longValue(),
              ((Number) refused.details().get("limit")).longValue()));
    }
  }

  /**
   * The walk from a group takes two hops more than the model's own; where that passes the most
   * hops, the run says so in the core's words, for the hops asked and for the neighbors listed.
   *
   * <p>Assumptions: in memory; the most hops is 6; six hops asked, or six neighbor counts listed.
   */
  @Test void theHopsAGroupTakesAreSaidWhereTheyPassTheMost() throws Exception {
    try (Connection connection = shop(false)) {
      Schema schema = described("frames", connection, false);
      var hops = AmbiguousLinksTest.warningsOf("VALUE_ENTITY", () -> PredictiveQuery.parse(GENDER_AND_PROMOTION)
          .materialize(schema, relational(BOTH).option("num_hops", 6).build()));
      assertEquals(List.of("[VALUE_ENTITY] The two hops from each group of (customers.gender, promotions.promotion_id) "
          + "to the rows of \"sales\" it counts are two of the 6 hops the model is shown, so the neighborhood of "
          + "those rows is shallower than for a prediction per row of \"sales\"."),
          hops.stream().map(line -> line.substring(line.indexOf("[VALUE_ENTITY]")))
              .filter(line -> line.contains("hops from each group")).toList());
      var neighbors = AmbiguousLinksTest.warningsOf("VALUE_ENTITY", () -> PredictiveQuery.parse(GENDER_AND_PROMOTION)
          .materialize(schema, relational(BOTH).option("num_neighbors", List.of(8, 8, 8, 8, 8, 8)).build()))
          .stream().map(line -> line.substring(line.indexOf("[VALUE_ENTITY]")))
          .filter(line -> line.contains("num_neighbors")).toList();
      assertEquals(1, neighbors.size(), neighbors::toString);
      assertTrue(neighbors.get(0).startsWith("[VALUE_ENTITY] num_neighbors "), neighbors::toString);
      assertTrue(neighbors.get(0).endsWith(": its first entry is repeated for the two hops from each group of "
          + "(customers.gender, promotions.promotion_id) to the rows of \"sales\" it counts, and entries at its end "
          + "are dropped to keep 6 hops."), neighbors::toString);
    }
  }

  /**
   * The built-in DuckDB source is asked for the group's membership rows itself: the core's steps,
   * as Java's trace sees them, name its membership relation.
   *
   * <p>Assumptions: the kit behind the built-in source declares group memberships and every read of
   * them, so it groups the membership rows and reads them by seeds; both groups asked at 2024-03-01.
   */
  @Test void theBuiltInDuckDbSourceIsAskedForTheMembershipRows() throws Exception {
    try (Connection connection = shop(false)) {
      Schema schema = described("duckdb", connection, false);
      List<String> steps = new ArrayList<>();
      com.nvidia.sdm.internal.Trace.install(new com.nvidia.sdm.internal.Trace() {
        @Override public void stepped(Map<String, Object> step) {
          try {
            steps.add(new String(com.nvidia.sdm.internal.Json.write(step), java.nio.charset.StandardCharsets.UTF_8));
          } catch (com.nvidia.sdm.internal.Json.JsonException e) {
            throw new IllegalStateException(e);
          }
        }
      });
      try {
        PredictiveQuery.parse(GENDER_AND_PROMOTION).materialize(schema, relational(BOTH).build());
      } finally {
        com.nvidia.sdm.internal.Trace.install(null);
      }
      assertTrue(steps.stream().anyMatch(step -> step.contains("\"membership\":")),
          () -> steps.size() + " steps, none naming a membership");
    }
  }

  /** Each request the core sent a source while {@code action} ran, as the core wrote it. */
  @SuppressWarnings("unchecked")
  static List<Map<String, Object>> fetched(java.util.concurrent.Callable<?> action) throws Exception {
    List<Map<String, Object>> sent = java.util.Collections.synchronizedList(new ArrayList<>());
    com.nvidia.sdm.internal.Trace.install(new com.nvidia.sdm.internal.Trace() {
      @Override public void stepped(Map<String, Object> step) {
        if (!"fetch".equals(step.get("step"))) return;
        for (Object each : (List<Object>) step.get("requests")) sent.add((Map<String, Object>) ((Map<String, Object>) each).get("request"));
      }
    });
    try {
      action.call();
    } finally {
      com.nvidia.sdm.internal.Trace.install(null);
    }
    return List.copyOf(sent);
  }

  /** The relation {@code request} names; empty for a request of none. */
  @SuppressWarnings("unchecked")
  static Map<String, Object> relationOf(Map<String, Object> request) {
    return request.get("table") instanceof Map<?, ?> table ? (Map<String, Object>) table : Map.of();
  }

  /** Whether {@code request} groups a membership relation: a side of its grouping is one. */
  static boolean groupsMembers(Map<String, Object> request) {
    return relationOf(request).get("group") instanceof Map<?, ?> group && group.get("sides") instanceof List<?> sides
        && sides.stream().anyMatch(side -> side instanceof Map<?, ?> each && each.get("table") instanceof Map<?, ?> table
            && table.containsKey("membership"));
  }

  /**
   * On the full route, the built-in DuckDB source is sent a grouping of the membership rows and
   * otherwise reads them only by seeds, in {@code neighbors} and {@code lookup}: never a scan of
   * them all.
   *
   * <p>Assumptions: the kit behind the built-in source declares group memberships and every read of
   * them; both groups asked at 2024-03-01.
   */
  @Test void theBuiltInDuckDbSourceIsNeverSentAScanOfAllTheMembershipRows() throws Exception {
    try (Connection connection = shop(false)) {
      Schema schema = described("duckdb", connection, false);
      List<Map<String, Object>> sent = fetched(
          () -> PredictiveQuery.parse(GENDER_AND_PROMOTION).materialize(schema, relational(BOTH).build()));
      List<Map<String, Object>> members = sent.stream().filter(request -> relationOf(request).containsKey("membership"))
          .toList();
      assertTrue(sent.stream().anyMatch(GroupsAcrossTablesTest::groupsMembers), sent::toString);
      assertFalse(members.isEmpty(), sent::toString);
      assertTrue(members.stream().allMatch(request -> List.of("neighbors", "lookup").contains(request.get("request"))),
          members::toString);
    }
  }

  /**
   * A sale with no bridge row is said with a count: one row of {@code sales.sale_id} matches no row
   * of {@code sale_promotions.sale_id} and counts for no group, in memory and on DuckDB alike.
   *
   * <p>Assumptions: the core's {@code group_rows_reaching_nothing.rs}: the promotion is read through
   * the bridge; sale 4 alone has no bridge row; no bridge row names a sale that does not exist, so
   * the link's own report says nothing; both groups asked at 2024-03-01.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aSaleWithNoBridgeRowIsSaidToCountForNoGroup(String route) throws Exception {
    try (Connection connection = shop(true)) {
      Schema schema = described(route, connection, true);
      var said = AmbiguousLinksTest.warningsOf("UNLINKED_ROWS",
          () -> PredictiveQuery.parse(THROUGH_THE_BRIDGE).materialize(schema, relational(BOTH).build()));
      assertEquals(List.of("[UNLINKED_ROWS] sales.sale_id: 1 row matches no row of sale_promotions.sale_id. "
          + "This row counts for no group."),
          said.stream().map(line -> line.substring(line.indexOf("[UNLINKED_ROWS]"))).toList());
    }
  }

  /** The shop above in SQLite, without the bridge, its days sold stored as ISO text, as SQLite stores a time. */
  static Connection sqliteShop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:sqlite::memory:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE customers (customer_id INTEGER, gender TEXT)");
      sql.execute("INSERT INTO customers VALUES (1, 'F'), (2, 'M'), (3, 'F')");
      sql.execute("CREATE TABLE promotions (promotion_id INTEGER, name TEXT)");
      sql.execute("INSERT INTO promotions VALUES (1, 'spring'), (2, 'summer')");
      sql.execute("CREATE TABLE sales (sale_id INTEGER, customer_id INTEGER, promotion_id INTEGER, amount REAL, "
          + "sold_at TEXT)");
      sql.execute("INSERT INTO sales VALUES (1, 1, 1, 10.0, '2023-11-22 00:00:00'), (2, 2, 2, 20.0, "
          + "'2024-02-10 00:00:00'), (3, 3, 1, 40.0, '2024-02-20 00:00:00'), (4, 1, NULL, 80.0, "
          + "'2024-02-25 00:00:00'), (5, 3, 1, 160.0, '2024-03-11 00:00:00')");
    }
    return connection;
  }

  /**
   * On the built-in SQLite source, each group is labelled by the sales it reaches, as in memory and
   * on DuckDB.
   *
   * <p>Assumptions: the hand counts of {@link #eachGroupIsLabelledByTheSalesItReaches}; the days
   * sold are stored as ISO text.
   */
  @Test void aGroupAcrossTablesOnSqliteGivesTheLabelsInMemory() throws Exception {
    try (Connection connection = sqliteShop()) {
      Schema schema = Schema.fromSource(SqliteSource.of(connection), FromSourceOptions.builder()
          .primaryKey("customers", "customer_id").primaryKey("promotions", "promotion_id")
          .primaryKey("sales", "sale_id").noTimeColumn("customers").noTimeColumn("promotions")
          .timeColumn("sales", "sold_at").relationships(LINKS).build());
      assertEquals(Map.of(
          "2023-12-02", Map.of("[F, 1]", 0.0),
          "2024-01-01", Map.of("[F, 1]", 0.0),
          "2024-01-31", Map.of("[F, 1]", 40.0),
          "2024-03-01", Map.of("[F, 1]", 160.0, "[M, 2]", 0.0)),
          labels(schema, GENDER_AND_PROMOTION, "2023-12-02", "2024-01-01", "2024-01-31", "2024-03-01"));
    }
  }

  /** The customer's group, each part written with its path, the promotion's ending at the key its one hop links to. */
  static final String WRITTEN = SPEND + "sales.customer_id -> customers.customer_id -> customers.gender, "
      + "sales.promotion_id -> promotions.promotion_id";

  /**
   * Each part written with its path, the promotion's ending at the key its one hop links to, is the
   * customer's group: the labels counted by hand, which the short spelling gives too.
   *
   * <p>Assumptions: sales link to customers and to promotions directly, so the short spelling follows
   * the same hops; the hand counts of {@link #eachGroupIsLabelledByTheSalesItReaches}.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aPartWrittenToTheKeyItLinksToIsTheShortSpelling(String route) throws Exception {
    try (Connection connection = shop(false)) {
      Schema schema = described(route, connection, false);
      String[] days = {"2023-12-02", "2024-01-01", "2024-01-31", "2024-03-01"};
      Map<String, Map<String, Double>> byHand = Map.of(
          "2023-12-02", Map.of("[F, 1]", 0.0),
          "2024-01-01", Map.of("[F, 1]", 0.0),
          "2024-01-31", Map.of("[F, 1]", 40.0),
          "2024-03-01", Map.of("[F, 1]", 160.0, "[M, 2]", 0.0));
      assertEquals(byHand, labels(schema, WRITTEN, days));
      assertEquals(byHand, labels(schema, GENDER_AND_PROMOTION, days));
    }
  }
}
