// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.Statement;
import java.time.LocalDate;
import java.util.*;
import java.util.concurrent.Callable;
import java.util.function.Function;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * A table that links to another table more than once.
 *
 * <p>Each order names the address it is billed to and the one it ships to, both pointing at
 * addresses. {@code FOR EACH orders.ship_to_address_id} names one of those links as the entity: the
 * entity table is addresses, and the labels count only the orders that reach an address through
 * ship-to. Both links stay in the graph. A self-link reads the same way: {@code FOR EACH
 * employees.manager_id} is the managers. {@code FOR EACH addresses.address_id}, which leaves the
 * link open, follows one link by the fixed tie rules and warns. The same fixture as the Python test
 * {@code test_ambiguous_links.py}.
 */
@SuppressWarnings("unchecked")
class AmbiguousLinksTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int WINDOW = 30;
  /** Days from ANCHOR. 5, 15 and 25 fall in its window; none sits on a window's edge. */
  static final int[] OFFSETS = {-20, 5, 15, 25, 40, 60};
  /** Address keys do not overlap order keys; 105 is reached by no order. */
  static final List<Long> ADDRESS_IDS = List.of(100L, 101L, 102L, 103L, 104L, 105L);
  /** Not a multiple of 30, six offsets by five addresses, so the links reach differently. */
  static final int ORDERS = 32;
  static final int EMPLOYEES = 12, EVENTS = 40;

  static final String BILL_TO = "bill_to_address_id", SHIP_TO = "ship_to_address_id",
      PAYER = "payer_address_id", SOLD_TO = "sold_to_address_id";
  static final List<String> FOUR = List.of(BILL_TO, PAYER, SHIP_TO, SOLD_TO);

  static final Map<String, String> KEYS = Map.of("addresses", "address_id", "orders", "order_id",
      "employees", "employee_id", "events", "event_id", "details", "detail_id");
  static final Map<String, String> TIMES = Map.of("orders", "placed", "events", "at", "details", "at");

  static List<Object> range(int n, Function<Integer, Object> value) {
    List<Object> out = new ArrayList<>();
    for (int i = 0; i < n; i++) out.add(value.apply(i));
    return out;
  }

  /** A table as column name to values; a time column holds days from ANCHOR. */
  static Map<String, List<Object>> table(String name) {
    Map<String, List<Object>> t = new LinkedHashMap<>();
    switch (name) {
      case "addresses" -> t.put("address_id", new ArrayList<>(ADDRESS_IDS));
      case "orders" -> {
        // Bill-to and ship-to agree on every fifth order (i = 4, 9, ...). The last has no ship-to.
        t.put("order_id", range(ORDERS, i -> (long) i));
        t.put(BILL_TO, range(ORDERS, i -> 100L + i % 5));
        t.put(SHIP_TO, range(ORDERS, i -> i == ORDERS - 1 ? null : 100L + (2 * i + 1) % 5));
        t.put(PAYER, range(ORDERS, i -> 100L + (i * i) % 5));
        t.put(SOLD_TO, range(ORDERS, i -> 100L + (i / 7) % 5));
        t.put("placed", range(ORDERS, i -> OFFSETS[i % OFFSETS.length]));
      }
      case "region_orders" -> {
        t = table("orders");
        t.put("region", range(ORDERS, i -> (long) (i % 3 / 2)));
      }
      case "details" -> {
        // Each line of an order, two per order, timed as its order.
        var placed = table("orders").get("placed");
        t.put("detail_id", range(2 * ORDERS, i -> (long) i));
        t.put("order_id", range(2 * ORDERS, i -> (long) (i / 2)));
        t.put("at", range(2 * ORDERS, i -> placed.get(i / 2)));
      }
      case "zoned_addresses" -> {
        // The first address is in zone 1.
        t.put("address_id", new ArrayList<>(ADDRESS_IDS));
        t.put("zone", List.of(1L, 0L, 0L, 0L, 0L, 0L));
      }
      case "agreeing_addresses" -> t.put("address_id", List.of(100L, 101L));
      case "agreeing_orders" -> {
        // Order 0 is billed and shipped to 100; order 1 billed to 100 and shipped to 101. Order 2
        // falls after the window and order 3 long before it, where the data has to start.
        t.put("order_id", List.of(0L, 1L, 2L, 3L));
        t.put(BILL_TO, List.of(100L, 100L, 101L, 101L));
        t.put(SHIP_TO, List.of(100L, 101L, 100L, 101L));
        t.put("placed", List.of(5, 10, 200, -200));
      }
      case "employees" -> {
        // Employee 0 has no manager; 1-3 report to 0, 4-7 to 1, 8-11 to 2.
        t.put("employee_id", range(EMPLOYEES, i -> (long) i));
        t.put("manager_id", range(EMPLOYEES, i -> i == 0 ? null : (long) (i < 4 ? 0 : i < 8 ? 1 : 2)));
      }
      case "events" -> {
        t.put("event_id", range(EVENTS, i -> (long) i));
        t.put("employee_id", range(EVENTS, i -> (long) (i % EMPLOYEES)));
        t.put("at", range(EVENTS, i -> OFFSETS[i % OFFSETS.length]));
      }
      default -> throw new IllegalArgumentException(name);
    }
    return t;
  }

  static Table arrow(RootAllocator allocator, Map<String, List<Object>> data) {
    List<FieldVector> columns = new ArrayList<>();
    try {
      for (var column : data.entrySet()) {
        String field = column.getKey();
        List<Object> values = column.getValue();
        FieldVector vector = TIMES.containsValue(field) ? new TimeStampMilliVector(field, allocator)
            : new BigIntVector(field, allocator);
        columns.add(vector);
        vector.allocateNew();
        for (int row = 0; row < values.size(); row++) {
          Object value = values.get(row);
          if (value == null) vector.setNull(row);
          else if (vector instanceof TimeStampMilliVector time)
            time.setSafe(row, ANCHOR.plusDays((Integer) value).toEpochDay() * 86_400_000L);
          else ((BigIntVector) vector).setSafe(row, (Long) value);
        }
        vector.setValueCount(values.size());
      }
      return new Table(columns);
    } finally {
      columns.forEach(FieldVector::close);
    }
  }

  /** A schema over the named tables, each as table name to the fixture it is read from. */
  static Schema schema(Map<String, String> sources, List<Relationship> links) {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (var source : sources.entrySet()) tables.put(source.getKey(), arrow(allocator, table(source.getValue())));
        Schema schema = Schema.fromData(tables);
        for (String name : sources.keySet()) {
          schema = schema.withPrimaryKey(name, KEYS.get(name));
          if (TIMES.containsKey(name)) schema = schema.withTimeColumn(name, TIMES.get(name));
        }
        return schema.withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static final Map<String, String> ADDRESSES_AND_ORDERS = linked("addresses", "addresses", "orders", "orders");

  static Map<String, String> linked(String... pairs) {
    Map<String, String> out = new LinkedHashMap<>();
    for (int i = 0; i < pairs.length; i += 2) out.put(pairs[i], pairs[i + 1]);
    return out;
  }

  static List<Relationship> links(String... columns) {
    return Arrays.stream(columns).map(c -> new Relationship("orders", c, "addresses", "address_id")).toList();
  }

  static final List<Relationship> TWO_LINKS = links(BILL_TO, SHIP_TO);

  static String countForEach(String entity) {
    return "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH " + entity;
  }

  /** One context label: an entity, its anchor as days from ANCHOR, and the label. */
  record Label(long entity, int anchor, double label) {}

  static Map<String, Object> payload(String query, Schema schema, List<Long> indices) throws Exception {
    Request request = PredictiveQuery.parse(query).materialize(schema,
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(indices)
            .anchorTime(ANCHOR.plusDays(90)).contextAnchorTime(ANCHOR).build());
    return (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
  }

  static List<Label> labelsOf(Map<String, Object> payload) {
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time"),
        target = columns.indexOf("TARGET");
    List<Label> out = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows")) {
      int day = (int) (LocalDate.parse(row.get(anchor).toString().substring(0, 10)).toEpochDay() - ANCHOR.toEpochDay());
      out.add(new Label(((Number) row.get(entity)).longValue(), day, ((Number) row.get(target)).doubleValue()));
    }
    return out;
  }

  /** The warnings of {@code code} {@code action} wrote to the warnings' log, on stderr. */
  static List<String> warningsOf(String code, Callable<?> action) throws Exception {
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    try {
      action.call();
    } finally {
      System.setErr(original);
    }
    return written.toString(StandardCharsets.UTF_8).lines().filter(l -> l.contains("[" + code + "]")).toList();
  }

  /** What {@code action} wrote to the warnings' log, which the tests' SLF4J binding writes to stderr. */
  static List<String> routeWarnings(Callable<?> action) throws Exception {
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    try {
      action.call();
    } finally {
      System.setErr(original);
    }
    return written.toString(StandardCharsets.UTF_8).lines().filter(l -> l.contains("[ROUTE_CHOSEN]")).toList();
  }

  /** The labels and the route warnings of a query. */
  record Said(List<Label> labels, List<String> warnings) {}

  static Said said(String query, Map<String, String> sources, List<Relationship> links) throws Exception {
    List<List<Label>> got = new ArrayList<>();
    var warnings = routeWarnings(() -> got.add(labelsOf(payload(query, schema(sources, links), List.of(100L)))));
    return new Said(got.get(0), warnings);
  }

  static Said said(String query, List<Relationship> links) throws Exception {
    return said(query, ADDRESSES_AND_ORDERS, links);
  }

  /**
   * The count each context row should carry, following {@code column} of {@code rows} alone, timed
   * by {@code time}. A null link reaches no entity.
   */
  static List<Double> expected(List<Label> labels, Map<String, List<Object>> rows, String column, String time) {
    List<Double> out = new ArrayList<>();
    for (Label label : labels) {
      double count = 0;
      for (int row = 0; row < rows.get(column).size(); row++) {
        Object entity = rows.get(column).get(row);
        int at = (Integer) rows.get(time).get(row);
        if (entity != null && (Long) entity == label.entity() && at > label.anchor() && at <= label.anchor() + WINDOW)
          count++;
      }
      out.add(count);
    }
    return out;
  }

  static List<Double> expected(List<Label> labels, String column) {
    return expected(labels, table("orders"), column, "placed");
  }

  static List<Double> values(List<Label> labels) {
    return labels.stream().map(Label::label).toList();
  }

  static void assertEveryAddressAtTheAnchor(List<Label> labels) {
    assertEquals(ADDRESS_IDS, labels.stream().filter(l -> l.anchor() == 0).map(Label::entity).sorted().toList(),
        labels::toString);
  }

  // --- naming the link as the entity ------------------------------------------------------------

  @Test void namingALinkCountsTheRowsThatReachThroughIt() throws Exception {
    for (String column : List.of(SHIP_TO, BILL_TO)) {
      var got = said(countForEach("orders." + column), TWO_LINKS);
      assertEveryAddressAtTheAnchor(got.labels());
      var want = expected(got.labels(), column);
      assertEquals(want, values(got.labels()), column);
      assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
      // The address no order names is there, and reaches nothing.
      assertTrue(got.labels().stream().filter(l -> l.entity() == 105L).allMatch(l -> l.label() == 0.0));
      // The link was named, so there was no choice to warn about.
      assertEquals(List.of(), got.warnings(), column);
    }
  }

  @Test void theTwoLinksGiveDifferentLabelsWhereTheDataDiffer() throws Exception {
    var ship = said(countForEach("orders." + SHIP_TO), TWO_LINKS).labels();
    var bill = said(countForEach("orders." + BILL_TO), TWO_LINKS).labels();
    assertNotEquals(expected(ship, SHIP_TO), expected(ship, BILL_TO), "the fixture no longer tells the links apart");
    Map<List<Object>, Double> billed = new HashMap<>();
    for (Label l : bill) billed.put(List.of(l.entity(), l.anchor()), l.label());
    assertEquals(ship.size(), bill.size());
    assertTrue(ship.stream().anyMatch(l -> !Objects.equals(billed.get(List.of(l.entity(), l.anchor())), l.label())),
        ship + " " + bill);
  }

  /** The entity table is addresses: the task names it, the predicted rows are the keys asked for. */
  @Test void namingALinkPredictsForTheTableItPointsAt() throws Exception {
    for (String column : List.of(SHIP_TO, BILL_TO)) {
      var payload = payload(countForEach("orders." + column), schema(ADDRESSES_AND_ORDERS, TWO_LINKS),
          List.of(103L, 101L));
      assertEquals(List.of("addresses"), ((Map<String, Object>) payload.get("task")).get("entity_table_names"));
      var predict = (Map<String, Object>) ((Map<String, Object>) payload.get("predict")).get("instance_table");
      int refs = ((List<String>) predict.get("columns")).indexOf("__kumo_entity_ref_0");
      assertEquals(List.of(103L, 101L), ((List<List<Object>>) predict.get("rows")).stream()
          .map(row -> ((Number) row.get(refs)).longValue()).toList());
      // Both links stay in the graph.
      Set<List<Object>> kept = new HashSet<>();
      for (var link : (List<Map<String, Object>>) ((Map<String, Object>) payload.get("schema")).get("relationships"))
        kept.add(Arrays.asList(link.get("source_table"), link.get("source_columns")));
      assertTrue(kept.contains(Arrays.asList("orders", List.of(BILL_TO))), kept::toString);
      assertTrue(kept.contains(Arrays.asList("orders", List.of(SHIP_TO))), kept::toString);
    }
  }

  // --- leaving the link open: a fixed pick and a warning ------------------------------------------

  static final String ALPHABETICAL = "since its link columns come first in alphabetical order";
  static final String REACH = "since more of the counted table's rows reach a row of the other";

  static String route(String column) {
    return "orders -> addresses (orders." + column + ")";
  }

  static void assertOneRouteWarning(List<String> said, String chosen, String rule, List<String> found) {
    assertEquals(1, said.size(), said::toString);
    String text = said.get(0);
    assertTrue(text.contains("the labels follow " + chosen + ", " + rule), text);
    assertTrue(text.contains("Routes found: " + String.join("; ", found) + ". To follow another"), text);
    assertTrue(text.contains("give the query via: via=["), text);
    assertTrue(text.contains("such as FOR EACH orders."), text);
  }

  /** Neither link is named as its key, and ship-to misses one order in 32: bill-to comes first by name. */
  @Test void leavingTheLinkOpenFollowsOneByTheTieRulesAndWarns() throws Exception {
    List<Relationship> reversed = new ArrayList<>(TWO_LINKS);
    Collections.reverse(reversed);
    for (List<Relationship> order : List.of(TWO_LINKS, reversed)) {
      var got = said(countForEach("addresses.address_id"), order);
      assertEveryAddressAtTheAnchor(got.labels());
      assertEquals(expected(got.labels(), BILL_TO), values(got.labels()));
      // Ship-to misses the last order, so bill-to reaches more (`path-choice.md`).
      assertOneRouteWarning(got.warnings(), route(BILL_TO), REACH, List.of(route(BILL_TO), route(SHIP_TO)));
    }
  }

  // --- four links to one table ----------------------------------------------------------------

  @Test void fourLinksFollowOneByTheTieRulesAndListAllFour() throws Exception {
    List<Relationship> written = links(FOUR.toArray(String[]::new));
    List<Relationship> reversed = new ArrayList<>(written);
    Collections.reverse(reversed);
    for (List<Relationship> order : List.of(written, reversed)) {
      var got = said(countForEach("addresses.address_id"), order);
      assertEveryAddressAtTheAnchor(got.labels());
      assertEquals(expected(got.labels(), BILL_TO), values(got.labels()));
      assertOneRouteWarning(got.warnings(), route(BILL_TO), ALPHABETICAL,
          FOUR.stream().map(AmbiguousLinksTest::route).toList());
    }
  }

  @Test void eachOfFourLinksCanBeNamed() throws Exception {
    for (String column : FOUR) {
      var got = said(countForEach("orders." + column), links(FOUR.toArray(String[]::new)));
      assertEveryAddressAtTheAnchor(got.labels());
      assertEquals(expected(got.labels(), column), values(got.labels()), column);
      assertEquals(List.of(), got.warnings(), column);
    }
  }

  /** Or the test above could not tell one link from another. */
  @Test void theFourLinksGiveFourDifferentAnswers() throws Exception {
    var labels = said(countForEach("addresses.address_id"), links(FOUR.toArray(String[]::new))).labels();
    assertEquals(FOUR.size(), FOUR.stream().map(c -> expected(labels, c)).distinct().count());
  }

  // --- an order whose two links agree -----------------------------------------------------------

  static Map<Long, Double> agreeingLabels(String entity) throws Exception {
    var labels = said(countForEach(entity), linked("addresses", "agreeing_addresses", "orders", "agreeing_orders"),
        TWO_LINKS).labels();
    Map<Long, Double> out = new TreeMap<>();
    for (Label l : labels) if (l.anchor() == 0) out.put(l.entity(), l.label());
    return out;
  }

  @Test void anOrderWhoseLinksAgreeCountsOnceThroughBillTo() throws Exception {
    assertEquals(Map.of(100L, 2.0, 101L, 0.0), agreeingLabels("orders." + BILL_TO));
  }

  @Test void anOrderWhoseLinksAgreeCountsOnceThroughShipTo() throws Exception {
    assertEquals(Map.of(100L, 1.0, 101L, 1.0), agreeingLabels("orders." + SHIP_TO));
  }

  @Test void anOrderWhoseLinksAgreeCountsOnceWithTheLinkLeftOpen() throws Exception {
    assertEquals(Map.of(100L, 2.0, 101L, 0.0), agreeingLabels("addresses.address_id"));
  }

  // --- a link from a table to itself ------------------------------------------------------------

  static final List<Relationship> SELF_LINKS = List.of(
      new Relationship("events", "employee_id", "employees", "employee_id"),
      new Relationship("employees", "manager_id", "employees", "employee_id"));

  static List<Label> employeeLabels(String entity) throws Exception {
    return labelsOf(payload("PREDICT COUNT(events.*, 0, 30, days) FOR EACH " + entity,
        schema(linked("employees", "employees", "events", "events"), SELF_LINKS), List.of(0L)));
  }

  /** {@code FOR EACH employees.manager_id} is the managers: each counts its reports' events. */
  @Test void aSelfLinkNamedAsTheEntityCountsPerManager() throws Exception {
    var labels = employeeLabels("employees.manager_id");
    assertEquals(range(EMPLOYEES, i -> (long) i),
        labels.stream().filter(l -> l.anchor() == 0).map(l -> (Object) l.entity()).sorted().toList(),
        labels::toString);
    var managers = table("employees").get("manager_id");
    var events = table("events");
    events.put("manager", events.get("employee_id").stream().map(e -> managers.get((int) (long) (Long) e)).toList());
    var want = expected(labels, events, "manager", "at");
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
    // Not the employee's own events, which is a different answer.
    var own = employeeLabels("employees.employee_id");
    assertEquals(expected(own, events, "employee_id", "at"), values(own));
    assertNotEquals(expected(labels, events, "employee_id", "at"), want);
  }

  // --- a condition on the linking table, and a route up to it ------------------------------------

  /** {@code WHERE orders.region = 1} chooses which orders reach an address, not which are predicted. */
  @Test void aConditionOnTheLinkingTableChoosesTheRowsThatCount() throws Exception {
    var got = said(countForEach("orders." + SHIP_TO + " WHERE orders.region = 1"),
        linked("addresses", "addresses", "orders", "region_orders"), TWO_LINKS);
    assertEveryAddressAtTheAnchor(got.labels());
    var rows = table("region_orders");
    Map<String, List<Object>> kept = new LinkedHashMap<>();
    for (String column : rows.keySet()) kept.put(column, new ArrayList<>());
    for (int row = 0; row < ORDERS; row++)
      if ((Long) rows.get("region").get(row) == 1L)
        for (String column : rows.keySet()) kept.get(column).add(rows.get(column).get(row));
    var want = expected(got.labels(), kept, SHIP_TO, "placed");
    assertEquals(want, values(got.labels()));
    assertNotEquals(expected(got.labels(), SHIP_TO), want, "the condition chose nothing");
    assertEquals(List.of(), got.warnings());
  }

  /** Details reach orders, then ship-to: each address counts the lines of the orders shipped to it. */
  @Test void aTableFurtherAwayFollowsARouteUpToTheNamedLink() throws Exception {
    List<Relationship> links = new ArrayList<>(TWO_LINKS);
    links.add(new Relationship("details", "order_id", "orders", "order_id"));
    var got = said("PREDICT COUNT(details.*, 0, 30, days) FOR EACH orders." + SHIP_TO,
        linked("addresses", "addresses", "orders", "orders", "details", "details"), links);
    assertEveryAddressAtTheAnchor(got.labels());
    var shipTo = table("orders").get(SHIP_TO);
    var rows = table("details");
    rows.put("address", rows.get("order_id").stream().map(o -> shipTo.get((int) (long) (Long) o)).toList());
    assertEquals(expected(got.labels(), rows, "address", "at"), values(got.labels()));
    assertEquals(List.of(), got.warnings());
  }

  static final String IN_REGION = countForEach("orders." + SHIP_TO + " WHERE orders.region = 1");

  /** A DuckDB database holding the named tables, each as table name to the fixture it is read from. */
  static Connection duckDb(Map<String, String> sources) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    for (var source : sources.entrySet()) {
      var t = table(source.getValue());
      List<String> columns = new ArrayList<>();
      for (String column : t.keySet())
        columns.add("\"" + column + "\" " + (TIMES.containsValue(column) ? "TIMESTAMP" : "BIGINT"));
      try (Statement statement = connection.createStatement()) {
        statement.execute("CREATE TABLE " + source.getKey() + " (" + String.join(", ", columns) + ")");
      }
      String marks = String.join(", ", Collections.nCopies(t.size(), "?"));
      try (PreparedStatement insert =
          connection.prepareStatement("INSERT INTO " + source.getKey() + " VALUES (" + marks + ")")) {
        int count = t.values().iterator().next().size();
        for (int row = 0; row < count; row++) {
          int at = 1;
          for (var column : t.entrySet()) {
            Object value = column.getValue().get(row);
            if (value != null && TIMES.containsValue(column.getKey()))
              insert.setObject(at, java.sql.Timestamp.valueOf(ANCHOR.plusDays((Integer) value).atStartOfDay()));
            else insert.setObject(at, value);
            at++;
          }
          insert.executeUpdate();
        }
      }
    }
    return connection;
  }

  static List<String> sortedLabels(List<Label> labels) {
    return labels.stream().map(l -> l.entity() + "|" + l.anchor() + "|" + l.label()).sorted().toList();
  }

  /** DuckDB reads the link column through the condition in SQL and gives the labels the frames give. */
  @Test void aDatabaseAppliesTheConditionOnTheLinkingTableItself() throws Exception {
    var sources = linked("addresses", "addresses", "orders", "region_orders");
    try (Connection connection = duckDb(sources)) {
      Schema database = Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("addresses", "address_id").primaryKey("orders", "order_id")
          .timeColumn("orders", "placed").relationships(TWO_LINKS).checkKeys(false).build());
      var pushed = labelsOf(payload(IN_REGION, database, List.of(100L)));
      var frames = labelsOf(payload(IN_REGION, schema(sources, TWO_LINKS), List.of(100L)));
      assertEquals(sortedLabels(frames), sortedLabels(pushed));
      var rows = table("region_orders");
      Map<String, List<Object>> kept = new LinkedHashMap<>();
      for (String column : rows.keySet()) kept.put(column, new ArrayList<>());
      for (int row = 0; row < ORDERS; row++)
        if ((Long) rows.get("region").get(row) == 1L)
          for (String column : rows.keySet()) kept.get(column).add(rows.get(column).get(row));
      assertEquals(expected(pushed, kept, SHIP_TO, "placed"), values(pushed));
    }
  }

  /**
   * {@code orders.region = 1 OR addresses.zone = 1} is read at the address's level: an address is
   * predicted where it is in zone 1 or some order in region 1 was shipped to it by the anchor, and
   * every order shipped to a kept address counts.
   */
  @Test void aConditionMixingTheLinkingTableAndTheEntityIsLifted() throws Exception {
    var sources = linked("addresses", "zoned_addresses", "orders", "region_orders");
    String query = countForEach("orders." + SHIP_TO + " WHERE orders.region = 1 OR addresses.zone = 1");
    List<List<Label>> got = new ArrayList<>();
    var lifted = warningsOf("VALUE_ENTITY",
        () -> got.add(labelsOf(payload(query, schema(sources, TWO_LINKS), List.of(100L)))));
    assertEquals(1, lifted.size(), lifted::toString);
    assertTrue(lifted.get(0).contains("orders." + SHIP_TO) && lifted.get(0).contains("orders.region"), lifted::toString);
    var labels = got.get(0);
    var rows = table("region_orders");
    var zone = table("zoned_addresses").get("zone");
    java.util.function.BiPredicate<Long, Integer> kept = (entity, anchor) -> {
      if ((Long) zone.get(ADDRESS_IDS.indexOf(entity)) == 1L) return true;
      for (int row = 0; row < ORDERS; row++)
        if ((Long) rows.get("region").get(row) == 1L && entity.equals(rows.get(SHIP_TO).get(row))
            && (Integer) rows.get("placed").get(row) <= anchor)
          return true;
      return false;
    };
    for (Label l : labels) assertTrue(kept.test(l.entity(), l.anchor()), l::toString);
    var atAnchor = labels.stream().filter(l -> l.anchor() == 0).map(Label::entity).sorted().toList();
    assertEquals(ADDRESS_IDS.stream().filter(e -> kept.test(e, 0)).toList(), atAnchor);
    assertTrue(atAnchor.size() < ADDRESS_IDS.size(), "the condition kept every address");
    assertEquals(expected(labels, SHIP_TO), values(labels));
  }
}
