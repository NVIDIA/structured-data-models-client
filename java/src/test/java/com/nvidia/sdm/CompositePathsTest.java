// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDate;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.apache.arrow.vector.util.Text;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Paths over a link of several columns, its ends written {@code T.(a, b)}: {@code Sales.(StoreKey,
 * Month) -> Budget.(StoreKey, Month)} is one hop over the link pairing both columns. It is written
 * beside the entity, in the middle of a route, in {@code ON} and in a filter, its columns in any
 * order. Every label is counted by hand, on frames and on DuckDB. The same shop as the Python test of
 * the same name.
 */
class CompositePathsTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final List<Relationship> LINKS = List.of(
      new Relationship("Budget", "StoreKey", "Stores", "StoreKey"),
      Relationship.of("Sales", Map.of("StoreKey", "StoreKey", "Month", "Month"), "Budget"),
      new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey"));
  /** The route from a store to its sales, through its budgets. */
  static final String THROUGH_BUDGETS = "Budget.StoreKey -> Budget.(StoreKey, Month) -> Sales.(StoreKey, Month)";

  /*
   * Days count from the anchor; the window is days 1 to 30.
   * Budgets (store, month, kind, day opened): (S1, 1, promo, 5), (S1, 2, plain, 40),
   * (S2, 1, plain, 10), (S2, 2, promo, -30).
   * Sales in the window, by budget: (S1, 1) sales 1 and 9, 5 + 11 = 16; (S1, 2) sale 2, 7;
   * (S2, 1) sales 3 and 6, 3 + 2 = 5; (S2, 2) sales 10 and 13, 13 + 8 = 21. Sales 7 (no month)
   * and 8 (month 9) name no budget; sales 4, 5, 11 and 12 fall outside the window.
   */
  /** Each budget's sales in the window, summed. */
  static final Map<Object, Double> BY_BUDGET = Map.of(
      List.of("S1", 1L), 16.0, List.of("S1", 2L), 7.0, List.of("S2", 1L), 5.0, List.of("S2", 2L), 21.0);
  /** Each store's sales through its budgets: S1 16 + 7, S2 5 + 21; S3 has no budget. */
  static final Map<Object, Double> SUM_BY_STORE = Map.of("S1", 23.0, "S2", 26.0, "S3", 0.0);
  /** Each store's sales through its budgets, counted: S1 sales 1, 2, 9; S2 sales 3, 6, 10, 13. */
  static final Map<Object, Double> COUNT_BY_STORE = Map.of("S1", 3.0, "S2", 4.0, "S3", 0.0);

  /** Which table is timed by which column, and which table has no time. */
  record Times(String table, String column, String untimed) {}

  /** Sales timed by their own day; {@code Budget.Opened} is a plain column. */
  static final Times SALES_DATED = new Times("Sales", "At", "Budget");
  /** Budgets timed by their opening; sales untimed. */
  static final Times BUDGETS_DATED = new Times("Budget", "Opened", "Sales");

  /**
   * Stores, their budgets keyed by store and month, customers and sales, in a new DuckDB: the
   * schema over them on each route, and the client's labels. A staffed shop adds staff, each working
   * at one store and making every other sale: a second route from a store to its sales.
   */
  static final class Shop implements AutoCloseable {
    final Connection connection;
    final Times times;
    final List<String> tables = new ArrayList<>(List.of("Stores", "Budget", "Customers", "Sales"));
    final List<Relationship> links = new ArrayList<>(LINKS);

    Shop(Times times) throws Exception {
      this(times, false);
    }

    Shop(Times times, boolean staffed) throws Exception {
      this.times = times;
      connection = DriverManager.getConnection("jdbc:duckdb:");
      try (var sql = connection.createStatement()) {
        sql.execute("CREATE TABLE Stores AS SELECT * FROM (VALUES ('S1'), ('S2'), ('S3')) t(StoreKey)");
        sql.execute("CREATE TABLE Budget AS SELECT StoreKey, \"Month\"::BIGINT \"Month\", Kind, "
            + "TIMESTAMP '2024-03-01' + day * INTERVAL '1 day' Opened FROM (VALUES ('S1', 1, 'promo', 5), "
            + "('S1', 2, 'plain', 40), ('S2', 1, 'plain', 10), ('S2', 2, 'promo', -30)) t(StoreKey, \"Month\", Kind, day)");
        sql.execute("CREATE TABLE Customers AS SELECT CustomerKey::BIGINT CustomerKey FROM (VALUES (1), (2), (3)) t(CustomerKey)");
        sql.execute("CREATE TABLE Sales AS SELECT SaleKey::BIGINT SaleKey, StoreKey, \"Month\"::BIGINT \"Month\", "
            + "CustomerKey::BIGINT CustomerKey, Amount::DOUBLE Amount, "
            + "TIMESTAMP '2024-03-01' + day * INTERVAL '1 day' \"At\" FROM (VALUES "
            + "(1, 'S1', 1, 1, 5, 2), (2, 'S1', 2, 1, 7, 10), (3, 'S2', 1, 2, 3, 5), (4, 'S2', 2, 2, 4, 40), "
            + "(5, 'S1', 2, 3, 1, -5), (6, 'S2', 1, 3, 2, 20), (7, 'S1', NULL, 1, 9, 3), (8, 'S2', 9, 2, 6, 4), "
            + "(9, 'S1', 1, 2, 11, 25), (10, 'S2', 2, 1, 13, 15), (11, 'S1', 1, 3, 17, -100), "
            + "(12, 'S2', 2, 3, 19, -60), (13, 'S2', 2, 1, 8, 28)) t(SaleKey, StoreKey, \"Month\", CustomerKey, Amount, day)");
        if (staffed) {
          sql.execute("CREATE TABLE Staff AS SELECT StaffKey::BIGINT StaffKey, StoreKey "
              + "FROM (VALUES (1, 'S2'), (2, 'S3')) t(StaffKey, StoreKey)");
          sql.execute("ALTER TABLE Sales ADD COLUMN StaffKey BIGINT");
          sql.execute("UPDATE Sales SET StaffKey = 1 + (SaleKey - 1) % 2");
          tables.add("Staff");
          links.add(new Relationship("Staff", "StoreKey", "Stores", "StoreKey"));
          links.add(new Relationship("Sales", "StaffKey", "Staff", "StaffKey"));
        }
      }
    }

    /** The shop's schema on {@code route}: keyed, timed and linked as declared, nothing inferred. */
    Schema schema(String route) throws Exception {
      if (route.equals("duckdb")) {
        var options = FromSourceOptions.builder()
            .primaryKey("Stores", "StoreKey").primaryKey("Budget", "StoreKey", "Month")
            .primaryKey("Customers", "CustomerKey").primaryKey("Sales", "SaleKey")
            .timeColumn(times.table(), times.column()).noTimeColumn(times.untimed()).relationships(links);
        if (tables.contains("Staff")) options.primaryKey("Staff", "StaffKey");
        return Schema.fromSource(DuckDbSource.of(connection), options.build());
      }
      try (RootAllocator allocator = new RootAllocator()) {
        Map<String, Table> read = new LinkedHashMap<>();
        try {
          for (String name : tables) read.put(name, Readers.readTable(connection, name, allocator));
          Schema schema = Schema.fromData(read).withPrimaryKey("Stores", "StoreKey")
              .withPrimaryKey("Budget", "StoreKey", "Month").withPrimaryKey("Customers", "CustomerKey")
              .withPrimaryKey("Sales", "SaleKey").withTimeColumn(times.table(), times.column())
              .withoutTimeColumn(times.untimed());
          if (tables.contains("Staff")) schema = schema.withPrimaryKey("Staff", "StaffKey");
          return schema.withRelationships(links);
        } finally {
          read.values().forEach(Table::close);
        }
      }
    }

    /** {@code query}'s label of each entity at the anchor, on {@code route}. */
    Map<Object, Double> labels(String query, String route) throws Exception {
      return CompositePathsTest.labels(schema(route), query, LabelsOptions.builder(100).anchorTime(ANCHOR).build());
    }

    /** What {@code query}'s labels are refused with on {@code route}. */
    StructuredDataException refusal(String query, String route) throws Exception {
      Schema schema = schema(route);
      return assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(query)
          .labels(schema, LabelsOptions.builder(100).anchorTime(ANCHOR).build()).close());
    }

    @Override public void close() throws java.sql.SQLException {
      connection.close();
    }
  }

  /** Each entity's label, an entity of several columns as the list of its parts in the table's order. */
  static Map<Object, Double> labels(Schema schema, String query, LabelsOptions options) throws Exception {
    Map<Object, Double> out = new HashMap<>();
    try (var table = PredictiveQuery.parse(query).labels(schema, options);
        var entities = table.getVectorCopy(0); var targets = table.getVectorCopy(2)) {
      for (int at = 0; at < table.getRowCount(); at++)
        assertNull(out.put(id(entities.getObject(at)), ((Number) targets.getObject(at)).doubleValue()));
    }
    return out;
  }

  /** An ID as Java values: text as a string, a tuple as the list of its parts in order. */
  static Object id(Object value) {
    if (value instanceof Map<?, ?> parts) return parts.values().stream().map(CompositePathsTest::id).toList();
    if (value instanceof Text text) return text.toString();
    return value;
  }

  /** The paths a refusal says to write in place of {@code item}. */
  static List<String> listed(StructuredDataException refusal, String item) {
    String said = "Write one of these in place of '" + item + "': ";
    String text = refusal.getMessage();
    assertTrue(text.contains(said), text);
    List<String> paths = new ArrayList<>();
    Matcher found = Pattern.compile("'([^']+)'").matcher(text.split(Pattern.quote(said), 2)[1]);
    while (found.find()) paths.add(found.group(1));
    return paths;
  }

  /**
   * Each budget's sales in the window, summed, are its label with the hop {@code Sales.(StoreKey,
   * Month)} written or left out.
   *
   * <p>Assumptions: both stores hold months 1 and 2, so a hop over one column would give a budget
   * another's sales; sales 7 and 8 name no budget.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aHopOfSeveralColumnsLabelsAlikeWrittenOrNot(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED)) {
      assertEquals(BY_BUDGET, shop.labels("PREDICT SUM(Sales.(StoreKey, Month) -> Sales.Amount, 0, 30, days) "
          + "FOR EACH Budget.(StoreKey, Month)", route));
      assertEquals(BY_BUDGET, shop.labels(
          "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Budget.(StoreKey, Month)", route));
    }
  }

  /**
   * A key written month first, in the entity or in a path item, labels each budget by its sales,
   * summed, and its ID is (store, month), the key's declared order.
   *
   * <p>Assumptions: the key is declared (StoreKey, Month); a store is text and a month a number, so
   * an ID in the other order is another list.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aKeyInAnyOrderLabelsInItsDeclaredOrder(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED)) {
      for (String query : List.of(
          "PREDICT SUM(Sales.(Month, StoreKey) -> Sales.Amount, 0, 30, days) FOR EACH Budget.(Month, StoreKey)",
          "PREDICT SUM(Budget.(Month, StoreKey) -> Sales.(Month, StoreKey) -> Sales.Amount, 0, 30, days) "
              + "FOR EACH Budget.(StoreKey, Month)"))
        assertEquals(BY_BUDGET, shop.labels(query, route), query);
    }
  }

  /**
   * A route from a store through its budgets, its second hop over both columns, labels each store
   * by its budgets' sales, summed or counted.
   *
   * <p>Assumptions: no link joins sales and stores; sales 7 and 8 fall in the window, name a store
   * and no budget, and count for no store; store S3 has no budget.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aHopOfSeveralColumnsInTheMiddleOfARoute(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED)) {
      assertEquals(SUM_BY_STORE, shop.labels(
          "PREDICT SUM(" + THROUGH_BUDGETS + " -> Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey", route));
      assertEquals(COUNT_BY_STORE, shop.labels(
          "PREDICT COUNT(" + THROUGH_BUDGETS + " -> Sales.*, 0, 30, days) FOR EACH Stores.StoreKey", route));
    }
  }

  /**
   * A window over untimed sales, {@code ON} their budget's opening, counts each sale by the opening
   * of the one budget its store and month name, the path to the date written or the date named. S1
   * counts sales 1, 9 and 11 of budget (S1, 1), opened on day 5; S2 sales 3 and 6 of (S2, 1), opened
   * on day 10.
   *
   * <p>Assumptions: budgets (S1, 2) and (S2, 2) open outside the window; sales 7 and 8 name no budget,
   * so no date.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void onDatesEachSaleThroughALinkOfSeveralColumns(String route) throws Exception {
    try (Shop shop = new Shop(BUDGETS_DATED)) {
      for (String on : List.of(
          "Sales.(StoreKey, Month) -> Budget.(StoreKey, Month) -> Budget.Opened", "Budget.Opened"))
        assertEquals(Map.of("S1", 3.0, "S2", 2.0, "S3", 0.0), shop.labels("PREDICT COUNT(" + THROUGH_BUDGETS
            + " -> Sales.*, 0, 30, days ON " + on + ") FOR EACH Stores.StoreKey", route), on);
    }
  }

  /**
   * A filter on the kind of a sale's budget, read on the one budget its store and month name, keeps
   * each customer's promo sales, the path to the column written or the column named. Customer 1 has
   * sale 1 of (S1, 1) and sales 10 and 13 of (S2, 2), 5 + 13 + 8 = 26; customer 2 sale 9 of (S1, 1),
   * 11; customer 3 none in the window.
   *
   * <p>Assumptions: customers reach sales by a link of their own, only the filter reads budgets;
   * budgets (S1, 1) and (S2, 2) are promo; sales 7 and 8 name no budget, so no kind.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aFilterReadsAColumnAcrossALinkOfSeveralColumns(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED)) {
      for (String kind : List.of(
          "Sales.(StoreKey, Month) -> Budget.(StoreKey, Month) -> Budget.Kind", "Budget.Kind"))
        assertEquals(Map.of(1L, 26.0, 2L, 11.0, 3L, 0.0), shop.labels("PREDICT SUM(Sales.Amount WHERE "
            + kind + " = 'promo', 0, 30, days) FOR EACH Customers.CustomerKey", route), kind);
    }
  }

  /**
   * A tuple as a path's last item, a tuple of one column, and a column twice in one tuple are each
   * refused as a syntax error saying what it expected.
   *
   * <p>Assumptions: the shop's schema holds every column named.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aMisshapenKeyIsASyntaxError(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED)) {
      Map<String, String> expected = Map.of(
          "PREDICT SUM(Sales.(StoreKey, Month), 0, 30, days) FOR EACH Stores.StoreKey",
          "Expected '->' after a key of several columns",
          "PREDICT SUM(Sales.(StoreKey) -> Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey",
          "Expected at least two key columns",
          "PREDICT SUM(Sales.(StoreKey, StoreKey) -> Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey",
          "Expected a column the key does not already name");
      for (var each : expected.entrySet()) {
        var refusal = shop.refusal(each.getKey(), route);
        assertEquals("INVALID_REQUEST", refusal.code(), refusal.getMessage());
        assertEquals("PQL_PARSE_SYNTAX", refusal.details().get("reason"), refusal.getMessage());
        assertTrue(refusal.getMessage().contains(each.getValue()), refusal.getMessage());
      }
    }
  }

  /** Sales summed for each store, no path written. */
  static final String PER_STORE = "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Stores.StoreKey";

  /**
   * Sales summed for each store with no path written follow the one route, through budgets, and
   * label each store as that route written does: by its budgets' sales.
   *
   * <p>Assumptions: no link joins sales and stores; one route runs through budgets.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void theOneRouteRunsWithNoPathWritten(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED)) {
      assertEquals(SUM_BY_STORE, shop.labels(PER_STORE, route));
      assertEquals(SUM_BY_STORE, shop.labels(
          PER_STORE.replace("Sales.Amount", THROUGH_BUDGETS + " -> Sales.Amount"), route));
    }
  }

  /**
   * Sales summed for each store with no path written are refused where two routes reach them; the
   * refusal lists both, the route through budgets with the hop of several columns written as tuples,
   * and that route pasted in place of the column labels each store by its budgets' sales.
   *
   * <p>Assumptions: no link joins sales and stores; one route runs through budgets, the other
   * through the staff who made each sale.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void theRouteARefusalListsRunsWhenPasted(String route) throws Exception {
    try (Shop shop = new Shop(SALES_DATED, true)) {
      var refusal = shop.refusal(PER_STORE, route);
      assertEquals("PQL_JOIN_MISSING_FOREIGN_KEY", refusal.details().get("reason"), refusal.getMessage());
      String throughBudgets = THROUGH_BUDGETS + " -> Sales.Amount";
      assertEquals(Set.of(throughBudgets, "Staff.StoreKey -> Staff.StaffKey -> Sales.StaffKey -> Sales.Amount"),
          Set.copyOf(listed(refusal, "Sales.Amount")));
      assertEquals(SUM_BY_STORE, shop.labels(PER_STORE.replace("Sales.Amount", throughBudgets), route));
    }
  }
}
