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
 * An aggregation whose table and entity meet only at a shared parent.
 *
 * <p>{@code SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id}, where each card and
 * each transaction point at a customer, has no route that can be written: a route leaves cards by
 * their key, and cards reach customers only through {@code cards.customer_id}. So the query is
 * refused. Where transactions point at cards directly, that one key is followed. The same fixture
 * as the Python test of the same name.
 */
@SuppressWarnings("unchecked")
class RoutesThatMeetAtASharedParentTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int WINDOW = 30;
  /** Days from ANCHOR. 5, 15 and 25 fall in its window; none sits on a window's edge. */
  static final int[] OFFSETS = {-20, 5, 15, 25, 40, 60};
  /** The last customer has no transactions. */
  static final int CUSTOMERS = 5, TRANSACTIONS = 40;
  /** Cards 0 and 1 share customer 0. Card 5 has no customer; cards 6 and 7 name missing ones. */
  static final List<Long> CARD_CUSTOMERS = Arrays.asList(0L, 0L, 1L, 2L, 3L, null, 98L, 99L, 4L);

  static final Relationship CARDS_TO_CUSTOMERS = new Relationship("cards", "customer_id", "customers", "customer_id");
  static final Relationship TRANSACTIONS_TO_CUSTOMERS =
      new Relationship("transactions", "customer_id", "customers", "customer_id");
  static final Relationship TRANSACTIONS_TO_CARDS = new Relationship("transactions", "card_id", "cards", "card_id");
  static final Relationship TRANSACTIONS_TO_MERCHANTS =
      new Relationship("transactions", "merchant_id", "merchants", "merchant_id");
  static final List<Relationship> SHARED_CUSTOMER = List.of(CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_CUSTOMERS);
  static final String QUERY = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id";

  static final Map<String, String> KEYS = Map.of("customers", "customer_id",
      "cards", "card_id", "merchants", "merchant_id", "transactions", "transaction_id");

  /** A table as column name to values; {@code at} holds days from ANCHOR. */
  static Map<String, List<Object>> table(String name) {
    Map<String, List<Object>> t = new LinkedHashMap<>();
    switch (name) {
      case "customers" -> {
        t.put("customer_id", range(CUSTOMERS, i -> (long) i));
        t.put("country_id", range(CUSTOMERS, i -> (long) (i % 2)));
      }
      case "cards" -> {
        t.put("card_id", range(CARD_CUSTOMERS.size(), i -> (long) i));
        t.put("customer_id", new ArrayList<>(CARD_CUSTOMERS));
      }
      case "merchants" -> {
        t.put("merchant_id", range(3, i -> (long) i));
        t.put("country_id", Arrays.asList(1L, 0L, 1L));
      }
      case "transactions" -> {
        // Customer 4 has none. card_id disagrees with the customers' cards, so a label read along it
        // differs from one read through customers.
        t.put("transaction_id", range(TRANSACTIONS, i -> (long) i));
        t.put("customer_id", range(TRANSACTIONS, i -> (long) (i % 4)));
        t.put("card_id", range(TRANSACTIONS, i -> (long) ((i * 3) % 5)));
        t.put("merchant_id", range(TRANSACTIONS, i -> (long) (i % 3)));
        t.put("amount", range(TRANSACTIONS, i -> i + 1.0));
        t.put("at", range(TRANSACTIONS, i -> OFFSETS[i % OFFSETS.length]));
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
    List<FieldVector> columns = new ArrayList<>();
    try {
      for (var column : table(name).entrySet()) {
        String field = column.getKey();
        List<Object> values = column.getValue();
        FieldVector vector = field.equals("at") ? new TimeStampMilliVector(field, allocator)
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
    Set<String> names = new TreeSet<>();
    for (Relationship link : links) {
      names.add(link.sourceTable());
      names.add(link.targetTable());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : names) tables.put(name, arrow(allocator, name));
        Schema schema = Schema.fromData(tables);
        for (String name : names) {
          schema = schema.withPrimaryKey(name, KEYS.get(name));
          if (name.equals("transactions")) schema = schema.withTimeColumn(name, "at");
        }
        return schema.withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** One context label: a card, its anchor as days from ANCHOR, and the label. */
  record Label(long entity, int anchor, double label) {}

  /** The context labels of the query over {@code links}. */
  static List<Label> labels(List<Relationship> links) throws Exception {
    Request request = PredictiveQuery.parse(QUERY).materialize(schema(links),
        MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(List.of(0L))
            .anchorTime(ANCHOR.plusDays(90)).contextAnchorTime(ANCHOR).build());
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time"),
        target = columns.indexOf("TARGET");
    List<Label> labels = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows")) {
      int day = (int) (LocalDate.parse(row.get(anchor).toString().substring(0, 10)).toEpochDay() - ANCHOR.toEpochDay());
      labels.add(new Label(((Number) row.get(entity)).longValue(), day, ((Number) row.get(target)).doubleValue()));
    }
    return labels;
  }

  /** The amount of the transactions in the window at {@code anchor} whose {@code column} holds {@code key}. */
  static double total(int anchor, String column, Long key) {
    var t = table("transactions");
    double sum = 0;
    for (int row = 0; row < TRANSACTIONS; row++) {
      int at = (Integer) t.get("at").get(row);
      if (at > anchor && at <= anchor + WINDOW && t.get(column).get(row).equals(key))
        sum += (Double) t.get("amount").get(row);
    }
    return sum;
  }

  /** Each card's label, computed directly: the transactions of its customer in the window. */
  static List<Double> throughCustomer(List<Label> labels) {
    return labels.stream().map(l -> total(l.anchor(), "customer_id", CARD_CUSTOMERS.get((int) l.entity()))).toList();
  }

  /** Each card's label along transactions.card_id, the upward route. */
  static List<Double> throughCard(List<Label> labels) {
    return labels.stream().map(l -> total(l.anchor(), "card_id", l.entity())).toList();
  }

  static List<Double> values(List<Label> labels) {
    return labels.stream().map(Label::label).toList();
  }

  /**
   * Cards and transactions meet only at customers: no path can be written, and the query is refused.
   *
   * <p>Assumptions: cards and transactions each point at customers; nothing else links them.
   */
  @Test void aRouteThroughASharedParentIsRefused() {
    var refused = assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(QUERY)
        .labels(schema(SHARED_CUSTOMER), LabelsOptions.builder(10).anchorTime(ANCHOR).build()));
    assertEquals("PQL_JOIN_MISSING_FOREIGN_KEY", refused.details().get("reason"), refused.getMessage());
  }

  /** transactions.card_id points at cards directly: that route is used, not the one through customers. */
  @Test void anUpwardRouteBeatsASharedParent() throws Exception {
    List<Relationship> links = new ArrayList<>(SHARED_CUSTOMER);
    links.add(TRANSACTIONS_TO_CARDS);
    var labels = labels(links);
    assertFalse(labels.isEmpty(), "no example was labelled");
    var want = throughCard(labels);
    assertNotEquals(throughCustomer(labels), want, "the fixture tells nothing apart");
    assertEquals(want, values(labels));
  }

  /** Cards point at customers and transactions at merchants: they meet nowhere. */
  @Test void noRouteAtAllIsStillRefused() {
    var refused = assertThrows(StructuredDataException.class, () -> labels(List.of(CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_MERCHANTS)));
    assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
  }
}
