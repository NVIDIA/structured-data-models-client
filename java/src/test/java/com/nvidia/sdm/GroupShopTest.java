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
import java.time.LocalDate;
import java.time.LocalDateTime;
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
 * A shop asked for each combination of two columns of one table, {@code FOR EACH customers.(city,
 * segment)}, and for each value of a date column, {@code FOR EACH customers.cohort}, in memory and
 * on DuckDB. A combination's ID is a tuple of its values in the order the query writes them, given
 * and read back as a list. The shop and its labels are those of the core's {@code
 * group_combinations.rs}; customers have no time column, so every group is an example at each
 * context anchor.
 *
 * <pre>
 * customer  city   cohort      segment     transactions (amount, day from 2024-03-01)
 * 1         Paris  2023-08-01  retail      (1, -100) (4, -70) (128, +10)
 * 2         Paris  2023-08-01  corporate   (2, -80) (16, -20)
 * 3         Lyon   2024-01-01  retail      (8, -40) (32, -15)
 * 4         Nice   2023-08-01  retail      (256, -95)
 * 5         Paris  2024-02-01  retail      (64, -5)
 * </pre>
 */
@SuppressWarnings("unchecked")
class GroupShopTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  /** The context anchors: 90, 60 and 30 days before {@code ANCHOR}. */
  static final List<LocalDateTime> ANCHORS = List.of(ANCHOR.minusDays(90), ANCHOR.minusDays(60), ANCHOR.minusDays(30));
  static final String COMBINATIONS =
      "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.(city, segment)";
  static final String COHORTS = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cohort";
  static final Relationship LINK = new Relationship("transactions", "cid", "customers", "cid");

  /** The shop above, in DuckDB. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE customers (cid BIGINT, city VARCHAR, joined TIMESTAMP, cohort DATE, segment VARCHAR)");
      sql.execute("INSERT INTO customers VALUES "
          + "(1, 'Paris', " + day.formatted(-200) + ", DATE '2023-08-01', 'retail'), "
          + "(2, 'Paris', " + day.formatted(-200) + ", DATE '2023-08-01', 'corporate'), "
          + "(3, 'Lyon', " + day.formatted(-45) + ", DATE '2024-01-01', 'retail'), "
          + "(4, 'Nice', " + day.formatted(-200) + ", DATE '2023-08-01', 'retail'), "
          + "(5, 'Paris', " + day.formatted(-10) + ", DATE '2024-02-01', 'retail')");
      sql.execute("CREATE TABLE transactions (tid BIGINT, cid BIGINT, amount DOUBLE, paid TIMESTAMP)");
      sql.execute("INSERT INTO transactions VALUES "
          + "(1, 1, 1.0, " + day.formatted(-100) + "), (2, 2, 2.0, " + day.formatted(-80) + "), "
          + "(3, 1, 4.0, " + day.formatted(-70) + "), (4, 3, 8.0, " + day.formatted(-40) + "), "
          + "(5, 2, 16.0, " + day.formatted(-20) + "), (6, 3, 32.0, " + day.formatted(-15) + "), "
          + "(7, 5, 64.0, " + day.formatted(-5) + "), (8, 1, 128.0, " + day.formatted(10) + "), "
          + "(9, 4, 256.0, " + day.formatted(-95) + ")");
    }
    return connection;
  }

  /** The shop's schema on {@code route}: keyed, linked, transactions dated by paid, customers undated. */
  static Schema described(String route, Connection connection) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("customers", "cid").primaryKey("transactions", "tid").noTimeColumn("customers")
          .timeColumn("transactions", "paid").relationships(List.of(LINK)).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("customers", "transactions"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("customers", "cid").withPrimaryKey("transactions", "tid")
            .withoutTimeColumn("customers").withTimeColumn("transactions", "paid").withRelationships(List.of(LINK));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /**
   * The shop's tables in a caller's own source that declares no grouped relations and no joins, so
   * every read of it goes through the fallback. The caller closes it, then {@code allocator}.
   */
  static GeneratedCasesTest.TablesSource fallback(Connection connection, RootAllocator allocator) throws Exception {
    Map<String, Table> tables = new LinkedHashMap<>();
    try {
      for (String name : List.of("customers", "transactions"))
        tables.put(name, Readers.readTable(connection, name, allocator));
      return new GeneratedCasesTest.TablesSource(tables);
    } finally {
      tables.values().forEach(Table::close);
    }
  }

  /** The shop's schema on {@code route}, the {@code custom} route over {@code fallback}. */
  static Schema described(String route, Connection connection, Source fallback) throws Exception {
    if (!route.equals("custom")) return described(route, connection);
    return Schema.fromSource(fallback, FromSourceOptions.builder().primaryKey("customers", "cid")
        .primaryKey("transactions", "tid").noTimeColumn("customers").timeColumn("transactions", "paid")
        .relationships(List.of(LINK)).build());
  }

  /** {@code query}'s labels at each context anchor, by the anchor's day, then by group as text. */
  static Map<String, Map<String, Double>> labels(Schema schema, String query) throws Exception {
    Map<String, Map<String, Double>> out = new TreeMap<>();
    for (LocalDateTime anchor : ANCHORS) {
      Map<String, Double> at = new TreeMap<>();
      CompositePathsTest.labels(schema, query, LabelsOptions.builder(10).anchorTime(anchor).build())
          .forEach((group, label) -> at.put(group.toString(), label));
      out.put(anchor.toLocalDate().toString(), at);
    }
    return out;
  }

  static MaterializeOptions.Builder relational(List<?> indices) {
    return MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(indices).anchorTime(ANCHOR);
  }

  /**
   * Each combination of city and segment is an entity of its own, labelled by its own customers'
   * transactions: Paris's customers of two segments are two entities. Each ID is the tuple (city,
   * segment).
   *
   * <p>Assumptions: by hand, the 30 days after each anchor hold: at 2023-12-02, transactions 2
   * (Paris corporate, 2) and 3 (Paris retail, 4); at 2024-01-01, transaction 4 (Lyon retail, 8); at
   * 2024-01-31, transactions 5 (Paris corporate, 16), 6 (Lyon retail, 32) and 7 (Paris retail, 64).
   * Nice's one transaction, day -95, is in no window.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void eachCityAndSegmentIsLabelledByItsOwnCustomers(String route) throws Exception {
    try (Connection connection = shop()) {
      assertEquals(Map.of(
          "2023-12-02", Map.of("[Lyon, retail]", 0.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 2.0,
              "[Paris, retail]", 4.0),
          "2024-01-01", Map.of("[Lyon, retail]", 8.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 0.0,
              "[Paris, retail]", 0.0),
          "2024-01-31", Map.of("[Lyon, retail]", 32.0, "[Nice, retail]", 0.0, "[Paris, corporate]", 16.0,
              "[Paris, retail]", 64.0)),
          labels(described(route, connection), COMBINATIONS));
    }
  }

  /**
   * A combination is given as a tuple of its values in the order the query writes them, and the
   * result names it so.
   *
   * <p>Assumptions: Paris retail is held by customers 1 and 5; the model answers 1.5.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aCombinationIsAskedForAndAnsweredAsATuple(String route) throws Exception {
    try (Connection connection = shop();
        AccuracyReportTest.Endpoint endpoint = new AccuracyReportTest.Endpoint(payload -> 1.5);
        SdmClient client = endpoint.client()) {
      Request request = PredictiveQuery.parse(COMBINATIONS)
          .materialize(described(route, connection), relational(List.of(List.of("Paris", "retail"))).build());
      assertEquals(1, request.predictRows());
      var result = client.predict(request, SdmClient.KUMO_RELATIONAL);
      assertEquals(List.of(List.of("Paris", "retail")),
          result.items().stream().map(item -> CompositePathsTest.id(item.id())).toList());
    }
  }

  /**
   * A combination no customer holds is refused as an unknown value, though each of its values is
   * held, naming the columns as the query writes them.
   *
   * <p>Assumptions: Lyon's one customer is retail; Paris's customer 2 is corporate.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aCombinationNoCustomerHoldsIsRefusedAsUnknown(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection);
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(COMBINATIONS)
          .materialize(schema, relational(List.of(List.of("Lyon", "corporate"))).build()));
      assertEquals(Optional.of("unknown_value"), refused.reason(), refused.getMessage());
      assertEquals("customers.(city, segment)", refused.details().get("column"), refused.getMessage());
    }
  }

  /**
   * An ID of the group with no city is refused saying what an ID of a group holds, its columns named
   * as the query writes them, in memory and on DuckDB alike.
   *
   * <p>Assumptions: the core's {@code group_combinations.rs}: the ID (no city, retail) names no city;
   * the refusal's reason is the sentence said.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void anIdMissingAPartIsRefusedSayingWhatAnIdOfTheGroupHolds(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection);
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(COMBINATIONS)
          .materialize(schema, relational(List.of(java.util.Arrays.asList(null, "retail"))).build()));
      assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
      assertEquals("Each ID of customers.(city, segment) must hold one value for each of its columns, in the order "
          + "the query writes them, each of that column's type.", refused.details().get("reason"), refused.getMessage());
    }
  }

  /**
   * {@code maxGroups} counts combinations: four asked, past a limit of three, is refused before
   * any model call as too many combinations.
   *
   * <p>Assumptions: the shop holds four combinations, each asked once.
   */
  @Test void maxGroupsCountsCombinations() throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described("frames", connection);
      List<List<String>> all = List.of(List.of("Lyon", "retail"), List.of("Nice", "retail"),
          List.of("Paris", "corporate"), List.of("Paris", "retail"));
      var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(COMBINATIONS)
          .materialize(schema, relational(all).maxGroups(3).build()));
      assertEquals(Optional.of("too_many_combinations"), refused.reason(), refused.getMessage());
      assertEquals(4L, ((Number) refused.details().get("groups")).longValue(), refused.getMessage());
      assertEquals(1, PredictiveQuery.parse(COMBINATIONS).materialize(schema, relational(all).maxGroups(4).build())
          .payloads().size());
    }
  }

  /**
   * Each date of a {@code DATE} column is one group, asked for by its date: the request sends the
   * same groups and labels on DuckDB, and on a caller's own source read through the fallback, as in
   * memory, each group named by its date's midnight.
   *
   * <p>Assumptions: by hand, cohort 2023-08-01 (customers 1, 2 and 4) holds 2 + 4 = 6 at
   * 2023-12-02, 0 at 2024-01-01 and 16 at 2024-01-31; cohort 2024-01-01 (customer 3) 0, 8 and 32;
   * cohort 2024-02-01 (customer 5) 0, 0 and 64.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "custom"})
  void aDateColumnGroupsOnDuckDbAsInMemory(String route) throws Exception {
    try (Connection connection = shop(); RootAllocator allocator = new RootAllocator();
        GeneratedCasesTest.TablesSource custom = route.equals("custom") ? fallback(connection, allocator) : null) {
      Request asked = PredictiveQuery.parse(COHORTS).materialize(described(route, connection, custom),
          relational(List.of(LocalDate.of(2023, 8, 1))).build());
      var payload = (Map<String, Object>) Json.read(asked.payloads().get(0).getBytes(StandardCharsets.UTF_8));
      Map<String, Map<String, Double>> byAnchor = new TreeMap<>();
      for (var row : PerValueEntitiesTest.rows((Map<String, Object>) ((Map<String, Object>) payload.get("context"))
          .get("instance_table"))) {
        byAnchor.computeIfAbsent(day(row.get("__kumo_anchor_time")), anchor -> new TreeMap<>())
            .put(day(row.get("__kumo_entity_ref_0")), ((Number) row.get("TARGET")).doubleValue());
      }
      assertEquals(Map.of(
          "2023-12-02", Map.of("2023-08-01", 6.0, "2024-01-01", 0.0, "2024-02-01", 0.0),
          "2024-01-01", Map.of("2023-08-01", 0.0, "2024-01-01", 8.0, "2024-02-01", 0.0),
          "2024-01-31", Map.of("2023-08-01", 16.0, "2024-01-01", 32.0, "2024-02-01", 64.0)), byAnchor);
      var predict = PerValueEntitiesTest.rows((Map<String, Object>) ((Map<String, Object>) payload.get("predict"))
          .get("instance_table"));
      assertEquals(List.of("2023-08-01T00:00:00"),
          predict.stream().map(row -> row.get("__kumo_entity_ref_0").toString().substring(0, 19)).toList());
    }
  }

  /**
   * The labels of a {@code DATE} group name each group by its date's midnight, on DuckDB and on a
   * caller's own source read through the fallback as in memory.
   *
   * <p>Assumptions: as above, at 2023-12-02; a midnight reads back as a {@code LocalDateTime}.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "custom"})
  void theLabelsOfADateGroupNameItsMidnight(String route) throws Exception {
    try (Connection connection = shop(); RootAllocator allocator = new RootAllocator();
        GeneratedCasesTest.TablesSource custom = route.equals("custom") ? fallback(connection, allocator) : null) {
      assertEquals(Map.of(LocalDateTime.of(2023, 8, 1, 0, 0), 6.0, LocalDateTime.of(2024, 1, 1, 0, 0), 0.0,
          LocalDateTime.of(2024, 2, 1, 0, 0), 0.0), CompositePathsTest.labels(described(route, connection, custom),
          COHORTS, LabelsOptions.builder(10).anchorTime(ANCHORS.get(0)).build()));
    }
  }

  /** A time the payload writes, by its day. */
  static String day(Object written) {
    return written.toString().substring(0, 10);
  }
}
