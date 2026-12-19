// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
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
 * addresses. {@code COUNT(orders.ship_to_address_id -> orders.*, ...) FOR EACH
 * addresses.address_id} writes one of those links: the labels count only the orders that reach an
 * address through ship-to. Both links stay in the graph. A self-link reads the same way: a path
 * through {@code employees.manager_id} counts the events of each employee's reports. With no path
 * written, two links into the address key are refused. The same fixture as the Python test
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
      case "details" -> {
        // Each line of an order, two per order, timed as its order.
        var placed = table("orders").get("placed");
        t.put("detail_id", range(2 * ORDERS, i -> (long) i));
        t.put("order_id", range(2 * ORDERS, i -> (long) (i / 2)));
        t.put("at", range(2 * ORDERS, i -> placed.get(i / 2)));
      }
      case "shipped_details" -> {
        // Only facts with a complete required route; the original details
        // oracle below already excludes the last order's unshipped lines.
        t = table("details");
        var shipTo = table("orders").get(SHIP_TO);
        var orderIds = t.get("order_id");
        var kept = new LinkedHashMap<String, List<Object>>();
        for (String column : t.keySet()) kept.put(column, new ArrayList<>());
        for (int row = 0; row < orderIds.size(); row++)
          if (shipTo.get((int) (long) (Long) orderIds.get(row)) != null)
            for (String column : t.keySet()) kept.get(column).add(t.get(column).get(row));
        t = kept;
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

  /** Each address's orders, along the link {@code orders.<column>} alone. */
  static String countThrough(String column) {
    return "PREDICT COUNT(orders." + column + " -> orders.*, 0, 30, days) FOR EACH addresses.address_id";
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

  /** The context labels of {@code query} over the named tables. */
  static List<Label> labelsFor(String query, Map<String, String> sources, List<Relationship> links)
      throws Exception {
    return labelsOf(payload(query, schema(sources, links), List.of(100L)));
  }

  static List<Label> labelsFor(String query, List<Relationship> links) throws Exception {
    return labelsFor(query, ADDRESSES_AND_ORDERS, links);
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

  // --- writing the link the query follows ----------------------------------------------------------

  /**
   * The written link counts the orders that reach each address through it alone.
   *
   * <p>Assumptions: two links join orders to addresses; address 105 is named by none.
   */
  @Test void aWrittenLinkCountsTheRowsThatReachThroughIt() throws Exception {
    for (String column : List.of(SHIP_TO, BILL_TO)) {
      var labels = labelsFor(countThrough(column), TWO_LINKS);
      assertEveryAddressAtTheAnchor(labels);
      var want = expected(labels, column);
      assertEquals(want, values(labels), column);
      assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
      // The address no order names is there, and reaches nothing.
      assertTrue(labels.stream().filter(l -> l.entity() == 105L).allMatch(l -> l.label() == 0.0));
    }
  }

  @Test void theTwoLinksGiveDifferentLabelsWhereTheDataDiffer() throws Exception {
    var ship = labelsFor(countThrough(SHIP_TO), TWO_LINKS);
    var bill = labelsFor(countThrough(BILL_TO), TWO_LINKS);
    assertNotEquals(expected(ship, SHIP_TO), expected(ship, BILL_TO), "the fixture no longer tells the links apart");
    Map<List<Object>, Double> billed = new HashMap<>();
    for (Label l : bill) billed.put(List.of(l.entity(), l.anchor()), l.label());
    assertEquals(ship.size(), bill.size());
    assertTrue(ship.stream().anyMatch(l -> !Objects.equals(billed.get(List.of(l.entity(), l.anchor())), l.label())),
        ship + " " + bill);
  }

  /**
   * The entity table is addresses: the task names it, the predicted rows are the keys asked for,
   * and both links stay in the graph.
   *
   * <p>Assumptions: the query writes one of the two links from orders to addresses.
   */
  @Test void aWrittenLinkPredictsForTheTableItPointsAt() throws Exception {
    for (String column : List.of(SHIP_TO, BILL_TO)) {
      var payload = payload(countThrough(column), schema(ADDRESSES_AND_ORDERS, TWO_LINKS),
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

  // --- leaving the link open is refused ------------------------------------------------------------

  /**
   * With no path written, two links into the address key are refused, and the refusal names both,
   * in either order of declaration.
   *
   * <p>Assumptions: the links reach different addresses from the same orders.
   */
  @Test void leavingTheLinkOpenRequiresAChoiceDespiteDifferentReach() {
    List<Relationship> reversed = new ArrayList<>(TWO_LINKS);
    Collections.reverse(reversed);
    for (List<Relationship> order : List.of(TWO_LINKS, reversed)) {
      var error = assertThrows(StructuredDataException.class,
          () -> labelsFor(countForEach("addresses.address_id"), order));
      assertEquals("PQL_JOIN_AMBIGUOUS_FOREIGN_KEY", error.details().get("reason"));
      assertTrue(error.getMessage().contains(BILL_TO) && error.getMessage().contains(SHIP_TO));
    }
  }

  // --- four links to one table ---------------------------------------------------------------------

  /**
   * With no path written, four links into the address key are refused, and the refusal lists all
   * four.
   *
   * <p>Assumptions: all four columns of orders point at {@code addresses.address_id}.
   */
  @Test void fourLinksRequireAChoiceAndListAllFour() {
    List<Relationship> written = links(FOUR.toArray(String[]::new));
    List<Relationship> reversed = new ArrayList<>(written);
    Collections.reverse(reversed);
    for (List<Relationship> order : List.of(written, reversed)) {
      var error = assertThrows(StructuredDataException.class,
          () -> labelsFor(countForEach("addresses.address_id"), order));
      assertEquals("PQL_JOIN_AMBIGUOUS_FOREIGN_KEY", error.details().get("reason"));
      assertTrue(FOUR.stream().allMatch(error.getMessage()::contains));
    }
  }

  /**
   * Each of four links, written in the path, counts along itself.
   *
   * <p>Assumptions: all four columns of orders point at {@code addresses.address_id}.
   */
  @Test void eachOfFourLinksCanBeWritten() throws Exception {
    for (String column : FOUR) {
      var labels = labelsFor(countThrough(column), links(FOUR.toArray(String[]::new)));
      assertEveryAddressAtTheAnchor(labels);
      assertEquals(expected(labels, column), values(labels), column);
    }
  }

  /** Or the test above could not tell one link from another. */
  @Test void theFourLinksGiveFourDifferentAnswers() throws Exception {
    var labels = labelsFor(countThrough(BILL_TO), links(FOUR.toArray(String[]::new)));
    assertEquals(FOUR.size(), FOUR.stream().map(c -> expected(labels, c)).distinct().count());
  }

  // --- an order whose two links agree --------------------------------------------------------------

  static Map<Long, Double> agreeingLabels(String query) throws Exception {
    var labels = labelsFor(query, linked("addresses", "agreeing_addresses", "orders", "agreeing_orders"),
        TWO_LINKS);
    Map<Long, Double> out = new TreeMap<>();
    for (Label l : labels) if (l.anchor() == 0) out.put(l.entity(), l.label());
    return out;
  }

  /**
   * An order billed and shipped to one address counts once along the written link.
   *
   * <p>Assumptions: order 0 names address 100 by both links.
   */
  @Test void anOrderWhoseLinksAgreeCountsOnceThroughBillTo() throws Exception {
    assertEquals(Map.of(100L, 2.0, 101L, 0.0), agreeingLabels(countThrough(BILL_TO)));
  }

  @Test void anOrderWhoseLinksAgreeCountsOnceThroughShipTo() throws Exception {
    assertEquals(Map.of(100L, 1.0, 101L, 1.0), agreeingLabels(countThrough(SHIP_TO)));
  }

  @Test void agreeingValuesStillRequireAChoiceWhenTheLinkIsLeftOpen() {
    assertThrows(StructuredDataException.class, () -> agreeingLabels(countForEach("addresses.address_id")));
  }

  // --- a link from a table to itself ---------------------------------------------------------------

  static final List<Relationship> SELF_LINKS = List.of(
      new Relationship("events", "employee_id", "employees", "employee_id"),
      new Relationship("employees", "manager_id", "employees", "employee_id"));

  /** Each employee's count of events, along {@code path}, written before {@code events.*}. */
  static List<Label> employeeLabels(String path) throws Exception {
    return labelsOf(payload("PREDICT COUNT(" + path + "events.*, 0, 30, days) FOR EACH employees.employee_id",
        schema(linked("employees", "employees", "events", "events"), SELF_LINKS), List.of(0L)));
  }

  /**
   * A path through {@code employees.manager_id} counts, for each employee, the events of the
   * employees who report to them.
   *
   * <p>Assumptions: employee 0 has no manager; 1-3 report to 0, 4-7 to 1, 8-11 to 2.
   */
  @Test void aPathThroughASelfLinkCountsPerManager() throws Exception {
    var labels = employeeLabels("employees.manager_id -> employees.employee_id -> events.employee_id -> ");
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
    var own = employeeLabels("");
    assertEquals(expected(own, events, "employee_id", "at"), values(own));
    assertNotEquals(expected(labels, events, "employee_id", "at"), want);
  }

  // --- a table further along the written link ------------------------------------------------------

  /**
   * Details reach orders, then ship-to: each address counts the lines of the orders shipped to it.
   *
   * <p>Assumptions: details are timed as their order; lines of the unshipped order are left out.
   */
  @Test void aTableFurtherAwayIsCountedThroughTheWrittenLink() throws Exception {
    List<Relationship> links = new ArrayList<>(TWO_LINKS);
    links.add(new Relationship("details", "order_id", "orders", "order_id"));
    var labels = labelsFor("PREDICT COUNT(orders." + SHIP_TO + " -> orders.order_id -> details.order_id -> "
            + "details.*, 0, 30, days) FOR EACH addresses.address_id",
        linked("addresses", "addresses", "orders", "orders", "details", "shipped_details"), links);
    assertEveryAddressAtTheAnchor(labels);
    var shipTo = table("orders").get(SHIP_TO);
    var rows = table("details");
    rows.put("address", rows.get("order_id").stream().map(o -> shipTo.get((int) (long) (Long) o)).toList());
    assertEquals(expected(labels, rows, "address", "at"), values(labels));
  }
}
