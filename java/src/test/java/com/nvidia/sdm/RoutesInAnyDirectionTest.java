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
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * Routes that step down a link as well as up: many-to-many through a bridge table, a link to a repeated column
 * inside a longer route, and the values of a column of a table reached through a shared parent. An entity's label
 * aggregates the set of sales the route joins to it, each once (owner, 1 Dec). The same cases as
 * {@code test_routes_in_any_direction.py}; the design is {@code routes-in-any-direction.md}.
 */
@SuppressWarnings("unchecked")
class RoutesInAnyDirectionTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);
  static final int[] OFFSETS = {-40, -20, 1, 10, 29, 30, 31, 45};
  static final int SALES = 32;

  /** A table as column name to values: Long, Double, String, or Integer days from ANCHOR for a time. */
  static Map<String, List<Object>> sales(Map<String, List<Object>> links) {
    Map<String, List<Object>> t = new LinkedHashMap<>();
    t.put("sale_id", range(SALES, i -> (long) i));
    t.put("amount", range(SALES, i -> (double) (i % 7 + 1)));
    t.put("at", range(SALES, i -> OFFSETS[i % OFFSETS.length]));
    links.forEach((column, values) -> t.put(column, range(SALES, i -> values.get(i % values.size()))));
    return t;
  }

  static List<Object> range(int n, Function<Integer, Object> value) {
    List<Object> out = new ArrayList<>();
    for (int i = 0; i < n; i++) out.add(value.apply(i));
    return out;
  }

  static Table arrow(RootAllocator allocator, Map<String, List<Object>> table) {
    List<FieldVector> columns = new ArrayList<>();
    try {
      for (var column : table.entrySet()) {
        String field = column.getKey();
        List<Object> values = column.getValue();
        Object sample = values.stream().filter(Objects::nonNull).findFirst().orElseThrow();
        FieldVector vector = sample instanceof Integer ? new TimeStampMilliVector(field, allocator)
            : sample instanceof Double ? new Float8Vector(field, allocator)
            : sample instanceof String ? new VarCharVector(field, allocator) : new BigIntVector(field, allocator);
        columns.add(vector);
        vector.allocateNew();
        for (int row = 0; row < values.size(); row++) {
          Object value = values.get(row);
          if (value == null) vector.setNull(row);
          else if (vector instanceof TimeStampMilliVector time)
            time.setSafe(row, ANCHOR.plusDays((Integer) value).toEpochDay() * 86_400_000L);
          else if (vector instanceof Float8Vector floats) floats.setSafe(row, (Double) value);
          else if (vector instanceof VarCharVector text) text.setSafe(row, ((String) value).getBytes(StandardCharsets.UTF_8));
          else ((BigIntVector) vector).setSafe(row, (Long) value);
        }
        vector.setValueCount(values.size());
      }
      return new Table(columns);
    } finally {
      columns.forEach(FieldVector::close);
    }
  }

  /** A shape: its tables, keys, links, the entity, and each entity's sales, computed directly. */
  record Shape(Map<String, Map<String, List<Object>>> tables, Map<String, String> keys, List<Relationship> links,
      String entity, List<Object> indices, Function<Object, Set<Integer>> members) {}

  static Shape manyToMany() {
    Map<String, List<Object>> bridge = new LinkedHashMap<>();
    // Every sale in promotion 1 or 2, and a third of them in the other one too.
    List<Object> saleOf = new ArrayList<>(), promotionOf = new ArrayList<>();
    for (int i = 0; i < SALES; i++) {
      saleOf.add((long) i);
      promotionOf.add((long) (1 + i % 2));
    }
    for (int i = 0; i < SALES / 3; i++) {
      saleOf.add((long) (3 * i));
      promotionOf.add((long) (2 - (3 * i) % 2));
    }
    bridge.put("link_id", range(saleOf.size(), i -> (long) i));
    bridge.put("sale_id", saleOf);
    bridge.put("promotion_id", promotionOf);
    Map<String, Map<String, List<Object>>> tables = new LinkedHashMap<>();
    tables.put("promotions", Map.of("promotion_id", List.of(1L, 2L, 3L)));
    tables.put("sale_promotions", bridge);
    tables.put("sales", sales(Map.of()));
    return new Shape(tables, Map.of("promotions", "promotion_id", "sale_promotions", "link_id", "sales", "sale_id"),
        List.of(new Relationship("sale_promotions", "sale_id", "sales", "sale_id"),
            new Relationship("sale_promotions", "promotion_id", "promotions", "promotion_id")),
        "promotions.promotion_id", List.of(1L, 2L, 3L), promotion -> {
          Set<Integer> out = new TreeSet<>();
          for (int row = 0; row < saleOf.size(); row++)
            if (promotionOf.get(row).equals(promotion)) out.add((int) (long) (Long) saleOf.get(row));
          return out;
        });
  }

  static Shape repeatedColumnInAChain() {
    List<Object> shopCity = List.of("Paris", "Lyon", "Paris", "Nice");
    List<Object> shopRegion = Arrays.asList(1L, 1L, 2L, null);
    Map<String, List<Object>> shops = new LinkedHashMap<>();
    shops.put("shop_id", List.of(1L, 2L, 3L, 4L));
    shops.put("city", shopCity);
    shops.put("region_id", shopRegion);
    List<Object> saleCity = Arrays.asList("Paris", "Lyon", "Nice", "Rome", null);
    Map<String, Map<String, List<Object>>> tables = new LinkedHashMap<>();
    tables.put("regions", Map.of("region_id", List.of(1L, 2L, 3L)));
    tables.put("shops", shops);
    tables.put("sales", sales(Map.of("city", saleCity)));
    return new Shape(tables, Map.of("regions", "region_id", "shops", "shop_id", "sales", "sale_id"),
        List.of(new Relationship("sales", "city", "shops", "city"),
            new Relationship("shops", "region_id", "regions", "region_id")),
        "regions.region_id", List.of(1L, 2L, 3L), region -> {
          Set<Object> cities = new HashSet<>();
          for (int s = 0; s < 4; s++) if (region.equals(shopRegion.get(s))) cities.add(shopCity.get(s));
          Set<Integer> out = new TreeSet<>();
          for (int i = 0; i < SALES; i++) {
            Object city = saleCity.get(i % saleCity.size());
            if (city != null && cities.contains(city)) out.add(i);
          }
          return out;
        });
  }

  static Shape valuesThroughASharedParent() {
    List<Object> cardOwner = Arrays.asList(1L, 2L, 2L, 3L, null);
    List<Object> cardCity = List.of("Paris", "Lyon", "Paris", "Nice", "Rome");
    Map<String, List<Object>> cards = new LinkedHashMap<>();
    cards.put("card_id", List.of(1L, 2L, 3L, 4L, 5L));
    cards.put("owner_id", cardOwner);
    cards.put("city", cardCity);
    List<Object> saleOwner = Arrays.asList(1L, 2L, 3L, 4L, null);
    Map<String, Map<String, List<Object>>> tables = new LinkedHashMap<>();
    tables.put("owners", Map.of("owner_id", List.of(1L, 2L, 3L, 4L)));
    tables.put("cards", cards);
    tables.put("sales", sales(Map.of("owner_id", saleOwner)));
    return new Shape(tables, Map.of("owners", "owner_id", "cards", "card_id", "sales", "sale_id"),
        List.of(new Relationship("cards", "owner_id", "owners", "owner_id"),
            new Relationship("sales", "owner_id", "owners", "owner_id")),
        "cards.city", List.of("Lyon", "Nice", "Paris"), city -> {
          Set<Object> owners = new HashSet<>();
          for (int c = 0; c < 5; c++) if (city.equals(cardCity.get(c)) && cardOwner.get(c) != null) owners.add(cardOwner.get(c));
          Set<Integer> out = new TreeSet<>();
          for (int i = 0; i < SALES; i++) {
            Object owner = saleOwner.get(i % saleOwner.size());
            if (owner != null && owners.contains(owner)) out.add(i);
          }
          return out;
        });
  }

  static Schema schema(Shape shape) {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        shape.tables().forEach((name, table) -> tables.put(name, arrow(allocator, table)));
        Schema schema = Schema.fromData(tables);
        for (String name : tables.keySet()) schema = schema.withPrimaryKey(name, shape.keys().get(name));
        return schema.withTimeColumn("sales", "at").withRelationships(shape.links());
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static void assertLabelsAreTheRowsJoinedOnce(Shape shape) throws Exception {
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    Request request;
    try {
      request = PredictiveQuery.parse("PREDICT SUM(sales.amount, 0, 30, days) FOR EACH " + shape.entity())
          .materialize(schema(shape), MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(shape.indices()).anchorTime(ANCHOR.plusDays(60)).contextAnchorTime(ANCHOR).build());
    } finally {
      System.setErr(original);
    }
    String said = written.toString(StandardCharsets.UTF_8);
    assertFalse(said.contains("__kumo_"), said);
    assertTrue(said.contains("ROUTE_CHOSEN"), said);
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time"),
        target = columns.indexOf("TARGET");
    var rows = (List<List<Object>>) table.get("rows");
    assertFalse(rows.isEmpty());
    for (List<Object> row : rows) {
      Object key = row.get(entity) instanceof Number n ? (Object) n.longValue() : row.get(entity);
      long day = LocalDate.parse(row.get(anchor).toString().substring(0, 10)).toEpochDay() - ANCHOR.toEpochDay();
      double want = 0;
      for (int sale : shape.members().apply(key)) {
        int at = OFFSETS[sale % OFFSETS.length];
        if (at > day && at <= day + 30) want += sale % 7 + 1;
      }
      assertEquals(want, ((Number) row.get(target)).doubleValue(), 1e-4, key + " at " + day);
    }
  }

  @Test void manyToManyCountsASaleTowardEachOfItsPromotionsOnce() throws Exception {
    assertLabelsAreTheRowsJoinedOnce(manyToMany());
  }

  @Test void aLinkToARepeatedColumnIsAStepOfALongerRoute() throws Exception {
    assertLabelsAreTheRowsJoinedOnce(repeatedColumnInAChain());
  }

  @Test void theValuesOfATableReachedThroughASharedParentAreEntities() throws Exception {
    assertLabelsAreTheRowsJoinedOnce(valuesThroughASharedParent());
  }
}
