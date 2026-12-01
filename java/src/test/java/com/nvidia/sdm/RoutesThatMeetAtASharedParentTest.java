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
import java.util.function.Function;
import java.util.regex.Pattern;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * An aggregation whose table and entity meet at a shared parent.
 *
 * <p>{@code SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id}, where each card and
 * each transaction point at a customer, has no route going only upward from transactions to cards.
 * Each card's label is the total over the transactions of its customer; a card with no customer,
 * or one naming a customer that is not there, gets no label. A route going only upward beats one
 * through a shared parent, and the nearest shared parent wins. A {@code ROUTE_CHOSEN} warning names
 * the parent, lists every route found and counts the cards left without a label. The same fixture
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
  static final Set<Long> UNLABELLED_CARDS = Set.of(5L, 6L, 7L);

  static final Relationship CARDS_TO_CUSTOMERS = new Relationship("cards", "customer_id", "customers", "customer_id");
  static final Relationship TRANSACTIONS_TO_CUSTOMERS =
      new Relationship("transactions", "customer_id", "customers", "customer_id");
  static final Relationship TRANSACTIONS_TO_CARDS = new Relationship("transactions", "card_id", "cards", "card_id");
  static final Relationship TRANSACTIONS_TO_MERCHANTS =
      new Relationship("transactions", "merchant_id", "merchants", "merchant_id");
  static final Relationship CUSTOMERS_TO_COUNTRIES =
      new Relationship("customers", "country_id", "countries", "country_id");
  static final Relationship MERCHANTS_TO_COUNTRIES =
      new Relationship("merchants", "country_id", "countries", "country_id");
  static final List<Relationship> SHARED_CUSTOMER = List.of(CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_CUSTOMERS);
  static final String QUERY = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id";

  static final Map<String, String> KEYS = Map.of("countries", "country_id", "customers", "customer_id",
      "cards", "card_id", "merchants", "merchant_id", "transactions", "transaction_id");

  /** A table as column name to values; {@code at} holds days from ANCHOR. */
  static Map<String, List<Object>> table(String name) {
    Map<String, List<Object>> t = new LinkedHashMap<>();
    switch (name) {
      case "countries" -> t.put("country_id", range(2, i -> (long) i));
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

  /** The labels and the route warnings of the query over {@code links}. */
  record Said(List<Label> labels, List<String> warnings) {}

  static Said said(List<Relationship> links) throws Exception {
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    Request request;
    try {
      request = PredictiveQuery.parse(QUERY).materialize(schema(links),
          MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(List.of(0L))
              .anchorTime(ANCHOR.plusDays(90)).contextAnchorTime(ANCHOR).build());
    } finally {
      System.setErr(original);
    }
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
    var warnings = written.toString(StandardCharsets.UTF_8).lines().filter(l -> l.contains("[ROUTE_CHOSEN]")).toList();
    return new Said(labels, warnings);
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

  @Test void cardsCountTheTransactionsOfTheirCustomer() throws Exception {
    var got = said(SHARED_CUSTOMER);
    List<Long> labelled = new ArrayList<>();
    for (long card = 0; card < CARD_CUSTOMERS.size(); card++) if (!UNLABELLED_CARDS.contains(card)) labelled.add(card);
    assertEquals(labelled, got.labels().stream().filter(l -> l.anchor() == 0).map(Label::entity).sorted().toList(),
        got.labels()::toString);
    var want = throughCustomer(got.labels());
    assertEquals(want, values(got.labels()));
    assertTrue(want.stream().anyMatch(v -> v > 0), "nothing was reached");
    // The customer with no transactions reaches nothing.
    assertTrue(got.labels().stream().filter(l -> l.entity() == 8).allMatch(l -> l.label() == 0.0));
    assertEquals(1, got.warnings().size(), got.warnings()::toString);
    String text = got.warnings().get(0);
    assertTrue(text.contains("customers"), text);
    assertFalse(text.contains("FOR EACH cards.customer_id"), text);
  }

  @Test void twoCardsOfOneCustomerBothCarryItsTotal() throws Exception {
    var labels = said(SHARED_CUSTOMER).labels();
    Map<Integer, Double> first = new TreeMap<>(), second = new TreeMap<>();
    for (Label l : labels) {
      if (l.entity() == 0) first.put(l.anchor(), l.label());
      if (l.entity() == 1) second.put(l.anchor(), l.label());
    }
    assertFalse(first.isEmpty(), labels::toString);
    assertEquals(first, second);
    assertEquals(total(0, "customer_id", 0L), first.get(0));
    assertTrue(first.get(0) > 0);
  }

  /** Card 5 has no customer; cards 6 and 7 name missing ones: no label, and the warning counts three. */
  @Test void aCardWithNoCustomerOrAMissingOneGetsNoLabel() throws Exception {
    var got = said(SHARED_CUSTOMER);
    assertFalse(got.labels().isEmpty(), "no example was labelled");
    assertTrue(got.labels().stream().noneMatch(l -> UNLABELLED_CARDS.contains(l.entity())), got.labels()::toString);
    assertEquals(1, got.warnings().size(), got.warnings()::toString);
    String text = got.warnings().get(0);
    assertTrue(Pattern.compile("\\b" + UNLABELLED_CARDS.size() + "\\b").matcher(text).find(), text);
  }

  /** transactions.card_id points at cards directly: that route is used, not the one through customers. */
  @Test void anUpwardRouteBeatsASharedParent() throws Exception {
    List<Relationship> links = new ArrayList<>(SHARED_CUSTOMER);
    links.add(TRANSACTIONS_TO_CARDS);
    var labels = said(links).labels();
    assertFalse(labels.isEmpty(), "no example was labelled");
    var want = throughCard(labels);
    assertNotEquals(throughCustomer(labels), want, "the fixture tells nothing apart");
    assertEquals(want, values(labels));
  }

  /** Cards and transactions meet at customers, two links, and at countries, four links: customers wins. */
  @Test void theNearerSharedParentIsUsedAndBothAreListed() throws Exception {
    List<Relationship> links = new ArrayList<>(SHARED_CUSTOMER);
    links.addAll(List.of(CUSTOMERS_TO_COUNTRIES, TRANSACTIONS_TO_MERCHANTS, MERCHANTS_TO_COUNTRIES));
    var got = said(links);
    assertFalse(got.labels().isEmpty(), "no example was labelled");
    assertEquals(throughCustomer(got.labels()), values(got.labels()));
    assertEquals(1, got.warnings().size(), got.warnings()::toString);
    String text = got.warnings().get(0);
    assertTrue(text.contains("customers"), text);
    assertTrue(text.contains("countries"), text);
  }

  /** Cards point at customers and transactions at merchants: they meet nowhere. */
  @Test void noRouteAtAllIsStillRefused() {
    var refused = assertThrows(StructuredDataException.class, () -> said(List.of(CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_MERCHANTS)));
    assertEquals("INVALID_REQUEST", refused.code(), refused.getMessage());
  }
}
