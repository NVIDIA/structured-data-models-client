// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.time.LocalDate;
import java.util.*;
import java.util.function.Function;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * An aggregation over a table more than one link away from the entity.
 *
 * <p>The query writes the route in the aggregation, such as {@code SUM(orders.tid -> orders.oid ->
 * details.oid -> details.amount, 0, 30, days)}. Each label is the aggregate over the rows reached
 * along that route, with the window read off the aggregated table's own time column. With no path,
 * a table with no foreign key into the entity's key is refused. The same fixture as the Python test
 * of the same name.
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
  static final List<Relationship> TWO_HOPS = List.of(DETAILS_TO_ORDERS, ORDERS_TO_TERRITORIES);
  static final List<Relationship> THREE_HOPS = List.of(DETAILS_TO_ORDERS, ORDERS_TO_STORES, STORES_TO_TERRITORIES);
  /** The paths each route is written as, before the aggregated column. */
  static final String TWO_PATH = "orders.tid -> orders.oid -> details.oid -> ";
  static final String THREE_PATH = "stores.tid -> stores.sid -> orders.sid -> orders.oid -> details.oid -> ";

  static final Map<String, String> KEYS = Map.of("territories", "tid", "orders", "oid", "details", "did",
      "stores", "sid");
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
    return schema(links, null, false);
  }

  /**
   * A schema over the tables {@code links} join. {@code written}, such as {@code details.a_oid},
   * names the one of several links from details the query writes; null where there is one.
   */
  static Schema schema(List<Relationship> links, String written, boolean keepUnlinked) {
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
            && (written == null || written.equals("details." + link.sourceColumn()))).toList();
        if (!keepUnlinked && first.size() == 1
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

  static List<Label> contextLabels(String query, List<Relationship> links) throws Exception {
    return contextLabels(query, links, null);
  }

  /** The context's labels, one for each entity at each anchor; {@code written} as {@link #schema}. */
  static List<Label> contextLabels(String query, List<Relationship> links, String written) throws Exception {
    Schema built = schema(links, written, false);
    Request request = PredictiveQuery.parse(query).materialize(built,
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
    var labels = contextLabels("PREDICT SUM(" + TWO_PATH + "details.amount, 0, 30, days) FOR EACH territories.tid",
        TWO_HOPS);
    assertEveryEntityAtTheAnchor(labels);
    var want = expected(labels, TWO_HOPS, true, "details");
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
    // The territory with no orders reaches nothing.
    assertTrue(labels.stream().filter(l -> l.entity() == TERRITORIES - 1).allMatch(l -> l.label() == 0.0));
  }

  @Test void twoLinksCountWhatEachEntityReaches() throws Exception {
    var labels = contextLabels("PREDICT COUNT(" + TWO_PATH + "details.*, 0, 30, days) FOR EACH territories.tid",
        TWO_HOPS);
    assertEveryEntityAtTheAnchor(labels);
    assertEquals(expected(labels, TWO_HOPS, false, "details"), values(labels));
    assertTrue(labels.stream().filter(l -> l.entity() == TERRITORIES - 1).allMatch(l -> l.label() == 0.0));
  }

  /**
   * The last detail has no order and the last order no territory. Their amounts are in the window
   * and count for nobody: each territory gets what it reaches, and the run reports the two links
   * once each.
   *
   * <p>Assumptions: the tables keep their unlinked rows; {@link #expected} drops a row whose key is
   * empty on the way.
   */
  @Test void aNullKeyOnTheRequiredTargetPathCountsForNobody() throws Exception {
    var d = table("details");
    double unowned = 0;
    for (int row = 0; row < DETAILS; row++) {
      int at = (Integer) d.get("at").get(row);
      if (at <= 0 || at > WINDOW) continue;
      Object order = d.get("oid").get(row);
      if (order == null || (Long) order == ORDERS - 1) unowned += (Double) d.get("amount").get(row);
    }
    assertTrue(unowned > 0, "the fixture lost its unowned rows in the window");
    var labelled = PartialSourceJourneyTest.Labelled.of(schema(TWO_HOPS, null, true),
        "PREDICT SUM(" + TWO_PATH + "details.amount, 0, 30, days) FOR EACH territories.tid");
    List<Label> labels = new ArrayList<>();
    labelled.numbers().forEach((entity, label) -> labels.add(new Label(entity, 0, label)));
    assertEveryEntityAtTheAnchor(labels);
    assertEquals(expected(labels, TWO_HOPS, true, "details"), values(labels));
    assertEquals(List.of(PartialSourceJourneyTest.Labelled.report("details.oid", "orders.oid", 1, 0),
        PartialSourceJourneyTest.Labelled.report("orders.tid", "territories.tid", 1, 0)), labelled.reports());
  }

  @Test void threeLinksCountWhatEachEntityReaches() throws Exception {
    var labels = contextLabels("PREDICT COUNT(" + THREE_PATH + "details.*, 0, 30, days) FOR EACH territories.tid",
        THREE_HOPS);
    assertEveryEntityAtTheAnchor(labels);
    var want = expected(labels, THREE_HOPS, false, "details");
    assertEquals(want, values(labels));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
  }

  /** Reading the window off orders, the middle table, would be a different and wrong answer. */
  @Test void theWindowIsReadOffTheAggregatedTable() throws Exception {
    var labels = contextLabels("PREDICT SUM(" + TWO_PATH + "details.amount, 0, 30, days) FOR EACH territories.tid",
        TWO_HOPS);
    var right = expected(labels, TWO_HOPS, true, "details");
    assertNotEquals(right, expected(labels, TWO_HOPS, true, "orders"), "the fixture no longer tells the two apart");
    assertEquals(right, values(labels));
  }

  /** How many details reach a territory through their order by {@code column}: the order exists and names a territory. */
  static long reach(String column) {
    List<Object> keys = table("details").get(column), territories = table("orders").get("tid");
    return keys.stream().filter(k -> k != null && territories.get(((Long) k).intValue()) != null).count();
  }

  /**
   * Two links from details to orders, one to the next order: with no path the query is refused;
   * each written link sums along itself.
   *
   * <p>Assumptions: {@code details.b_oid} names the order after {@code details.oid}.
   */
  @Test void eachParallelLinkSelectsItsOwnChain() throws Exception {
    var byRole = new Relationship("details", "b_oid", "orders", "oid");
    List<Relationship> links = new ArrayList<>();
    links.add(byRole);
    links.addAll(TWO_HOPS);
    String query = "PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid";
    var error = assertThrows(StructuredDataException.class, () -> contextLabels(query, links));
    assertEquals("PQL_JOIN_MISSING_FOREIGN_KEY", error.details().get("reason"), error.getMessage());
    for (var selected : List.of(DETAILS_TO_ORDERS, byRole)) {
      String column = "details." + selected.sourceColumn();
      var labels = contextLabels(query.replace("details.amount",
          "orders.tid -> orders.oid -> " + column + " -> details.amount"), links, column);
      var followed = List.of(selected, ORDERS_TO_TERRITORIES);
      assertEquals(expected(labels, followed, true, "details"), values(labels));
      var other = selected.equals(byRole) ? TWO_HOPS : List.of(byRole, ORDERS_TO_TERRITORIES);
      assertNotEquals(expected(labels, other, true, "details"), values(labels));
    }
  }

  /**
   * Two links from details to orders with equal values: with no path the query is refused; each
   * written link gives the same counts.
   *
   * <p>Assumptions: {@code details.a_oid} copies {@code details.oid}.
   */
  @Test void identicalParallelLinksStillRequireAPath() throws Exception {
    String query = "PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid";
    var links = List.of(
        new Relationship("details", "oid", "orders", "oid"),
        new Relationship("details", "a_oid", "orders", "oid"), ORDERS_TO_TERRITORIES);
    assertEquals(reach("oid"), reach("a_oid"));
    var error = assertThrows(StructuredDataException.class, () -> contextLabels(query, links));
    assertEquals("PQL_JOIN_MISSING_FOREIGN_KEY", error.details().get("reason"), error.getMessage());
    for (String column : List.of("a_oid", "oid")) {
      var labels = contextLabels(query.replace("details.*",
          "orders.tid -> orders.oid -> details." + column + " -> details.*"), links, "details." + column);
      assertEquals(expected(labels, TWO_HOPS, false, "details"), values(labels));
    }
  }

  /** An average, minimum or maximum gives no label to an entity that reaches no rows. */
  @Test void anEntityThatReachesNoRowsHasNoLabel() throws Exception {
    var d = table("details");
    var o = table("orders");
    for (String aggregate : List.of("AVG", "MIN", "MAX")) {
      var labels = contextLabels("PREDICT " + aggregate + "(" + TWO_PATH
          + "details.amount, 0, 30, days) FOR EACH territories.tid", TWO_HOPS);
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
