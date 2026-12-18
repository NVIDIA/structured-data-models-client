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
 * An aggregation over a table more than one link away from the entity.
 *
 * <p>When exactly one shortest route of child-to-parent links joins the aggregated table to the
 * entity table, each label is the aggregate over the rows reached along that route, with the
 * window read off the aggregated table's own time column. Parallel relationships require via.
 * Where other routes join them,
 * the one with the fewest links is followed; among those, the one whose links hold a key on clearly
 * more rows; then the one whose link columns are named as their keys; then the first by its link
 * columns. A warning names the route, the rule that chose it and every route found. The same
 * fixture as the Python test of the same name.
 */
@SuppressWarnings("unchecked")
class AggregationAlongAChainTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int WINDOW = 30;
  /** Days from ANCHOR. 5, 15 and 25 fall in its window; none sits on a window's edge. */
  static final int[] OFFSETS = {-20, 5, 15, 25, 40, 60};
  static final int TERRITORIES = 5, ORDERS = 12, DETAILS = 40;

  static final Relationship DETAILS_TO_ORDERS = new Relationship("details", "oid", "orders", "oid");
  static final Relationship ORDERS_TO_TERRITORIES = new Relationship("orders", "tid", "territories", "tid");
  static final Relationship ORDERS_TO_STORES = new Relationship("orders", "sid", "stores", "sid");
  static final Relationship STORES_TO_TERRITORIES = new Relationship("stores", "tid", "territories", "tid");
  static final Relationship DETAILS_TO_SHIPMENTS = new Relationship("details", "shid", "shipments", "shid");
  static final Relationship SHIPMENTS_TO_TERRITORIES = new Relationship("shipments", "tid", "territories", "tid");
  static final List<Relationship> TWO_HOPS = List.of(DETAILS_TO_ORDERS, ORDERS_TO_TERRITORIES);
  static final List<Relationship> THREE_HOPS = List.of(DETAILS_TO_ORDERS, ORDERS_TO_STORES, STORES_TO_TERRITORIES);

  static final Map<String, String> KEYS = Map.of("territories", "tid", "orders", "oid", "details", "did",
      "stores", "sid", "shipments", "shid");
  static final Map<String, String> TIMES = Map.of("orders", "placed", "details", "at");

  /** A table as column name to values; a time column holds days from ANCHOR. */
  static Map<String, List<Object>> table(String name) {
    Map<String, List<Object>> t = new LinkedHashMap<>();
    switch (name) {
      case "territories" -> t.put("tid", range(TERRITORIES, i -> (long) i));
      case "orders" -> {
        // The last order has no territory. Even orders are placed inside the window at ANCHOR and
        // odd ones well before it, so a window read off orders disagrees with one read off details.
        t.put("oid", range(ORDERS, i -> (long) i));
        t.put("tid", range(ORDERS, i -> i == ORDERS - 1 ? null : (long) (i % 4)));
        t.put("sid", range(ORDERS, i -> (long) (i % 3)));
        t.put("placed", range(ORDERS, i -> i % 2 == 0 ? 10 : -61));
      }
      case "details" -> {
        // The last detail has no order.
        t.put("did", range(DETAILS, i -> (long) i));
        t.put("oid", range(DETAILS, i -> i == DETAILS - 1 ? null : (long) (i % ORDERS)));
        t.put("shid", range(DETAILS, i -> (long) (i % 4)));
        // Role links into orders, null where oid is: a_oid holds what oid holds, b_oid the next order.
        t.put("a_oid", range(DETAILS, i -> i == DETAILS - 1 ? null : (long) (i % ORDERS)));
        t.put("b_oid", range(DETAILS, i -> i == DETAILS - 1 ? null : (long) ((i + 1) % ORDERS)));
        t.put("amount", range(DETAILS, i -> i + 1.0));
        t.put("at", range(DETAILS, i -> OFFSETS[i % OFFSETS.length]));
      }
      case "stores" -> {
        t.put("sid", range(3, i -> (long) i));
        t.put("tid", Arrays.asList(0L, 2L, null));
      }
      case "shipments" -> {
        t.put("shid", range(4, i -> (long) i));
        t.put("tid", range(4, i -> (long) (3 - i)));
      }
      default -> throw new IllegalArgumentException(name);
    }
    return t;
  }

  static List<Object> range(int n, Function<Integer, Object> value) {
    List<Object> out = new ArrayList<>();
    for (int i = 0; i < n; i++) out.add(value.apply(i));
    return out;
  }

  static Table arrow(RootAllocator allocator, String name) {
    return arrow(allocator, name, null);
  }

  static Table arrow(RootAllocator allocator, String name, List<Integer> kept) {
    List<FieldVector> columns = new ArrayList<>();
    try {
      for (var column : table(name).entrySet()) {
        String field = column.getKey();
        List<Object> values = kept == null ? column.getValue()
            : kept.stream().map(column.getValue()::get).toList();
        FieldVector vector = TIMES.containsValue(field) ? new TimeStampMilliVector(field, allocator)
            : field.equals("amount") ? new Float8Vector(field, allocator) : new BigIntVector(field, allocator);
        columns.add(vector);
        vector.allocateNew();
        for (int row = 0; row < values.size(); row++) {
          Object value = values.get(row);
          if (value == null) vector.setNull(row);
          else if (vector instanceof TimeStampMilliVector time)
            time.setSafe(row, ANCHOR.plusDays((Integer) value).toEpochDay() * 86_400_000L);
          else if (vector instanceof Float8Vector floats) floats.setSafe(row, (Double) value);
          else ((BigIntVector) vector).setSafe(row, (Long) value);
        }
        vector.setValueCount(values.size());
      }
      return new Table(columns);
    } finally {
      columns.forEach(FieldVector::close);
    }
  }

  static Schema schema(List<Relationship> links) {
    return schema(links, List.of(), false);
  }

  static Schema schema(List<Relationship> links, List<String> via, boolean keepUnlinked) {
    Set<String> names = new LinkedHashSet<>();
    for (Relationship link : links) {
      names.add(link.sourceTable());
      names.add(link.targetTable());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        // Remove only details the selected arithmetic route never counted;
        // retain the original table() oracle and competing shipment fixtures.
        List<Integer> kept = null;
        var first = links.stream().filter(link -> link.sourceTable().equals("details")
            && (via.isEmpty() || via.contains("details." + link.sourceColumn()))).toList();
        if (!keepUnlinked && !links.contains(DETAILS_TO_SHIPMENTS) && first.size() == 1
            && first.get(0).targetTable().equals("orders")
            && (links.contains(ORDERS_TO_TERRITORIES)
                || links.contains(ORDERS_TO_STORES) && links.contains(STORES_TO_TERRITORIES))) {
          kept = new ArrayList<>();
          var details = table("details");
          var orders = table("orders");
          for (int row = 0; row < DETAILS; row++) {
            Long order = (Long) details.get(first.get(0).sourceColumn()).get(row);
            if (order == null) continue;
            Object territory = links.contains(ORDERS_TO_TERRITORIES)
                ? orders.get("tid").get(order.intValue())
                : table("stores").get("tid").get(((Long) orders.get("sid").get(order.intValue())).intValue());
            if (territory != null) kept.add(row);
          }
        }
        for (String name : names)
          tables.put(name, arrow(allocator, name, name.equals("details") ? kept : null));
        Schema schema = Schema.fromData(tables);
        for (String name : names) {
          schema = schema.withPrimaryKey(name, KEYS.get(name));
          if (TIMES.containsKey(name)) schema = schema.withTimeColumn(name, TIMES.get(name));
        }
        return schema.withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** One context label: an entity, its anchor as days from ANCHOR, and the label. */
  record Label(long entity, int anchor, double label) {}

  static List<Label> contextLabels(String query, List<Relationship> links, String... via) throws Exception {
    Schema built = schema(links, List.of(via), false);
    Request request = OwnClock.of(query, built).via(List.of(via)).materialize(built,
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(List.of(0L))
            .anchorTime(ANCHOR.plusDays(90)).contextAnchorTime(ANCHOR).build());
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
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

  /**
   * The label each context row should carry, computed directly: follow each row of the route's
   * first table up to the entity, reading the time off {@code timedOn}. A null key reaches nothing.
   */
  static List<Double> expected(List<Label> labels, List<Relationship> route, boolean sum, String timedOn) {
    var first = table(route.get(0).sourceTable());
    List<Long> entities = new ArrayList<>();
    List<Integer> times = new ArrayList<>();
    int rows = first.get(KEYS.get(route.get(0).sourceTable())).size();
    for (int row = 0; row < rows; row++) {
      Long up = (Long) first.get(route.get(0).sourceColumn()).get(row);
      Integer time = (Integer) first.get(TIMES.get(route.get(0).sourceTable())).get(row);
      for (Relationship link : route.subList(1, route.size())) {
        if (up == null) break;
        var parent = table(link.sourceTable());
        int at = parent.get(KEYS.get(link.sourceTable())).indexOf(up);
        if (link.sourceTable().equals(timedOn)) time = (Integer) parent.get(TIMES.get(timedOn)).get(at);
        up = (Long) parent.get(link.sourceColumn()).get(at);
      }
      entities.add(up);
      times.add(time);
    }
    List<Object> amounts = first.getOrDefault("amount", range(rows, i -> 0.0));
    List<Double> out = new ArrayList<>();
    for (Label label : labels) {
      double total = 0;
      for (int row = 0; row < rows; row++) {
        if (entities.get(row) == null || entities.get(row) != label.entity()) continue;
        int time = times.get(row);
        if (time > label.anchor() && time <= label.anchor() + WINDOW) total += sum ? (Double) amounts.get(row) : 1;
      }
      out.add(total);
    }
    return out;
  }

  static List<Double> values(List<Label> labels) {
    return labels.stream().map(Label::label).toList();
  }

  static void assertEveryEntityAtTheAnchor(List<Label> labels) {
    assertEquals(range(TERRITORIES, i -> (long) i),
        labels.stream().filter(l -> l.anchor() == 0).map(l -> (Object) l.entity()).sorted().toList(),
        labels::toString);
  }

  /** The same check one link up, where the client answers today: the oracle agrees with it. */
  @Test void oneLinkMatchesTheDirectComputation() throws Exception {
    var labels = contextLabels("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH territories.tid",
        List.of(ORDERS_TO_TERRITORIES));
    assertEveryEntityAtTheAnchor(labels);
    assertEquals(expected(labels, List.of(ORDERS_TO_TERRITORIES), false, "orders"), values(labels));
  }

  @Test void twoLinksSumWhatEachEntityReaches() throws Exception {
    var labels = contextLabels("PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid", TWO_HOPS);
    assertEveryEntityAtTheAnchor(labels);
    var want = expected(labels, TWO_HOPS, true, "details");
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
    // The territory with no orders reaches nothing.
    assertTrue(labels.stream().filter(l -> l.entity() == TERRITORIES - 1).allMatch(l -> l.label() == 0.0));
  }

  @Test void twoLinksCountWhatEachEntityReaches() throws Exception {
    var labels = contextLabels("PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid", TWO_HOPS);
    assertEveryEntityAtTheAnchor(labels);
    assertEquals(expected(labels, TWO_HOPS, false, "details"), values(labels));
    assertTrue(labels.stream().filter(l -> l.entity() == TERRITORIES - 1).allMatch(l -> l.label() == 0.0));
  }

  /** The last detail has no order and the last order no territory: their amounts belong to nobody. */
  @Test void aNullKeyOnTheRequiredTargetPathIsRejected() throws Exception {
    var d = table("details");
    double unowned = 0;
    for (int row = 0; row < DETAILS; row++) {
      int at = (Integer) d.get("at").get(row);
      if (at <= 0 || at > WINDOW) continue;
      Object order = d.get("oid").get(row);
      if (order == null || (Long) order == ORDERS - 1) unowned += (Double) d.get("amount").get(row);
    }
    assertTrue(unowned > 0, "the fixture lost its unowned rows in the window");
    var query = PredictiveQuery.parse(
        "PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid").windowOn("details");
    var built = schema(TWO_HOPS, List.of(), true);
    var error = assertThrows(StructuredDataException.class,
        () -> query.labels(built, LabelsOptions.builder(10).anchorTime(ANCHOR).build()));
    assertTrue(error.getMessage().contains("required links"), error.getMessage());
  }

  @Test void threeLinksCountWhatEachEntityReaches() throws Exception {
    var labels = contextLabels("PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid", THREE_HOPS);
    assertEveryEntityAtTheAnchor(labels);
    var want = expected(labels, THREE_HOPS, false, "details");
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
  }

  /** Reading the window off orders, the middle table, would be a different and wrong answer. */
  @Test void theWindowIsReadOffTheAggregatedTable() throws Exception {
    var labels = contextLabels("PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid", TWO_HOPS);
    var right = expected(labels, TWO_HOPS, true, "details");
    assertNotEquals(right, expected(labels, TWO_HOPS, true, "orders"), "the fixture no longer tells the two apart");
    assertEquals(right, values(labels));
  }

  static final String ORDERS_ROUTE = "details -> orders -> territories (details.oid, orders.tid)";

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

  static final String SHIPMENTS_ROUTE = "details -> shipments -> territories (details.shid, shipments.tid)";
  static final String FEWEST_LINKS = "since it has the fewest links";
  static final String REACH = "since more of the counted table's rows reach a row of the other";

  /**
   * How many details reach a territory through their order by {@code column} ({@code
   * path-choice.md}): the order exists and names a territory.
   */
  static long reach(String column) {
    List<Object> keys = table("details").get(column), territories = table("orders").get("tid");
    return keys.stream().filter(k -> k != null && territories.get(((Long) k).intValue()) != null).count();
  }

  static void assertOneRouteWarning(List<String> said, String chosen, String rule, List<String> found) {
    assertEquals(1, said.size(), said::toString);
    String text = said.get(0);
    assertTrue(text.contains("the expression follows " + chosen + ", " + rule), text);
    // Every other route is offered as the via that picks it; routes that differ at their last link
    // may also be chosen by naming it as the entity, and routes sharing it say so.
    assertTrue(text.contains("give the query via: via=["), text);
    long lastLinks = found.stream().map(r -> r.substring(r.lastIndexOf(' ') + 1)).distinct().count();
    if (lastLinks > 1) {
      assertTrue(text.contains("Routes found: " + String.join("; ", found) + ". To follow another"), text);
      assertTrue(text.contains("FOR EACH"), text);
    } else {
      assertTrue(text.contains("Routes found: " + String.join("; ", found) + ". The routes differ only before"),
          text);
      assertFalse(text.contains("FOR EACH"), text);
    }
  }

  /** The labels and the route warnings of a query over {@code links}. */
  record Said(List<Label> labels, List<String> warnings) {}

  static Said said(String query, List<Relationship> links) throws Exception {
    List<List<Label>> got = new ArrayList<>();
    var warnings = routeWarnings(() -> got.add(contextLabels(query, links)));
    return new Said(got.get(0), warnings);
  }

  /**
   * details.oid misses a row and orders.tid one in twelve, so the route through orders reaches
   * about 89% of details and the one through shipments every detail: more rows, in either order.
   */
  @Test void reachChoosesAmongRoutesAsShort() throws Exception {
    List<Relationship> links = new ArrayList<>(TWO_HOPS);
    links.addAll(List.of(DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES));
    List<Relationship> reversed = new ArrayList<>(links);
    Collections.reverse(reversed);
    var throughShipments = List.of(DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES);
    for (List<Relationship> order : List.of(links, reversed)) {
      var got = said("PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid", order);
      assertEveryEntityAtTheAnchor(got.labels());
      var want = expected(got.labels(), throughShipments, true, "details");
      assertEquals(want, values(got.labels()));
      assertNotEquals(expected(got.labels(), TWO_HOPS, true, "details"), want);
      assertOneRouteWarning(got.warnings(), SHIPMENTS_ROUTE, REACH, List.of(ORDERS_ROUTE, SHIPMENTS_ROUTE));
    }
  }

  @Test void eachParallelLinkSelectsItsOwnChain() throws Exception {
    var byRole = new Relationship("details", "b_oid", "orders", "oid");
    List<Relationship> links = new ArrayList<>();
    links.add(byRole);
    links.addAll(TWO_HOPS);
    String query = "PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid";
    var error = assertThrows(StructuredDataException.class, () -> contextLabels(query, links));
    assertTrue(error.getMessage().contains("via"));
    for (var selected : List.of(DETAILS_TO_ORDERS, byRole)) {
      var labels = contextLabels(query, links, "details." + selected.sourceColumn());
      var followed = List.of(selected, ORDERS_TO_TERRITORIES);
      assertEquals(expected(labels, followed, true, "details"), values(labels));
      var other = selected.equals(byRole) ? TWO_HOPS : List.of(byRole, ORDERS_TO_TERRITORIES);
      assertNotEquals(expected(labels, other, true, "details"), values(labels));
    }
  }

  @Test void identicalParallelLinksStillRequireVia() throws Exception {
    String query = "PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid";
    var links = List.of(
        new Relationship("details", "oid", "orders", "oid"),
        new Relationship("details", "a_oid", "orders", "oid"), ORDERS_TO_TERRITORIES);
    assertEquals(reach("oid"), reach("a_oid"));
    var error = assertThrows(StructuredDataException.class, () -> contextLabels(query, links));
    assertTrue(error.getMessage().contains("via"));
    for (String column : List.of("a_oid", "oid")) {
      var labels = contextLabels(query, links, "details." + column);
      assertEquals(expected(labels, TWO_HOPS, false, "details"), values(labels));
    }
  }

  @Test void oneRouteGivesNoRouteWarning() throws Exception {
    var got = said("PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid", TWO_HOPS);
    assertEquals(List.of(), got.warnings());
  }

  /** A route a link longer is there as well: the shortest is the one followed. */
  @Test void aLongerRouteBesideTheShortestLeavesTheShortestFollowed() throws Exception {
    List<Relationship> links = new ArrayList<>(THREE_HOPS);
    links.add(ORDERS_TO_TERRITORIES);
    List<List<Label>> got = new ArrayList<>();
    var said = routeWarnings(() -> got.add(contextLabels(
        "PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid", links)));
    var labels = got.get(0);
    assertEveryEntityAtTheAnchor(labels);
    var want = expected(labels, TWO_HOPS, true, "details");
    assertEquals(want, values(labels));
    assertNotEquals(expected(labels, THREE_HOPS, true, "details"), want);
    assertOneRouteWarning(said, ORDERS_ROUTE, FEWEST_LINKS, List.of(ORDERS_ROUTE,
        "details -> orders -> stores -> territories (details.oid, orders.sid, stores.tid)"));
  }

  /** An average, minimum or maximum gives no label to an entity that reaches no rows. */
  @Test void anEntityThatReachesNoRowsHasNoLabel() throws Exception {
    var d = table("details");
    var o = table("orders");
    for (String aggregate : List.of("AVG", "MIN", "MAX")) {
      var labels = contextLabels("PREDICT " + aggregate + "(details.amount, 0, 30, days) FOR EACH territories.tid",
          TWO_HOPS);
      assertFalse(labels.isEmpty(), aggregate);
      for (Label label : labels) {
        assertNotEquals(TERRITORIES - 1, label.entity(), aggregate);
        List<Double> hits = new ArrayList<>();
        for (int row = 0; row < DETAILS; row++) {
          Long order = (Long) d.get("oid").get(row);
          if (order == null) continue;
          Long territory = (Long) o.get("tid").get(o.get("oid").indexOf(order));
          int at = (Integer) d.get("at").get(row);
          if (territory != null && territory == label.entity() && at > label.anchor()
              && at <= label.anchor() + WINDOW) hits.add((Double) d.get("amount").get(row));
        }
        assertFalse(hits.isEmpty(), aggregate + " " + label);
        double want = switch (aggregate) {
          case "AVG" -> hits.stream().mapToDouble(Double::doubleValue).average().orElseThrow();
          case "MIN" -> Collections.min(hits);
          default -> Collections.max(hits);
        };
        assertEquals(want, label.label(), 1e-4, aggregate + " " + label);
      }
    }
  }
}
