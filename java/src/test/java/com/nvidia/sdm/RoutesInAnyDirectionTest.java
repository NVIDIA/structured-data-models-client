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
import java.util.function.Function;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Routes that step down a link as well as up: many-to-many through a bridge table, a link to a repeated column
 * inside a longer route, and the values of a column of a table reached through a shared parent. An entity's label
 * aggregates the set of sales the route joins to it, each once (owner, 1 Dec). A table with no key in the middle of
 * a route, a bridge or a child two turns take, is joined by its links alone, on frames and on DuckDB and SQLite. The
 * same cases as {@code test_routes_in_any_direction.py}; the design is {@code routes-in-any-direction.md}.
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

  /** Keep only facts previously counted by some entity; preserve original sale IDs and oracles. */
  static Map<String, List<Object>> linkedSales(
      Map<String, List<Object>> facts, String column, Set<Object> allowed) {
    List<Integer> kept = new ArrayList<>();
    for (int row = 0; row < facts.get(column).size(); row++)
      if (facts.get(column).get(row) != null && allowed.contains(facts.get(column).get(row))) kept.add(row);
    Map<String, List<Object>> out = new LinkedHashMap<>();
    facts.forEach((name, values) -> out.put(name, kept.stream().map(values::get).toList()));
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
    return manyToMany(true);
  }

  /** The bridge with a key of its own, or with none and its first three links repeated, each pair still once. */
  static Shape manyToMany(boolean keyed) {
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
    if (keyed) bridge.put("link_id", range(saleOf.size(), i -> (long) i));
    else
      for (int i = 0; i < 3; i++) {
        saleOf.add(saleOf.get(i));
        promotionOf.add(promotionOf.get(i));
      }
    bridge.put("sale_id", saleOf);
    bridge.put("promotion_id", promotionOf);
    Map<String, Map<String, List<Object>>> tables = new LinkedHashMap<>();
    tables.put("promotions", Map.of("promotion_id", List.of(1L, 2L, 3L)));
    tables.put("sale_promotions", bridge);
    tables.put("sales", sales(Map.of()));
    Map<String, String> keys = new HashMap<>(Map.of("promotions", "promotion_id", "sales", "sale_id"));
    if (keyed) keys.put("sale_promotions", "link_id");
    return new Shape(tables, keys,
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
    // Nice has no region, Rome no shop and null no city: none contributed.
    tables.put("sales", linkedSales(sales(Map.of("city", saleCity)), "city", Set.of("Paris", "Lyon")));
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
    // Owner 4 has no card and null no owner: neither contributed to a city.
    tables.put("sales", linkedSales(sales(Map.of("owner_id", saleOwner)), "owner_id", Set.of(1L, 2L, 3L)));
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

  /**
   * Two turns through a child with no key: {@code sales.product_id -> products <- stock -> shops}, {@code FOR EACH
   * shops.shop_id}. A (product, shop) pair repeats, and shop 4 stocks nothing.
   */
  static Shape twoTurnsThroughAKeylessChild() {
    List<Object> stockProduct = Arrays.asList(1L, 1L, 2L, 3L, 3L, 4L, null);
    List<Object> stockShop = List.of(1L, 2L, 2L, 1L, 1L, 3L, 3L);
    Map<String, List<Object>> stock = new LinkedHashMap<>();
    stock.put("product_id", stockProduct);
    stock.put("shop_id", stockShop);
    List<Object> saleProduct = Arrays.asList(1L, 2L, 3L, 4L, 5L, null);
    Map<String, Map<String, List<Object>>> tables = new LinkedHashMap<>();
    tables.put("shops", Map.of("shop_id", List.of(1L, 2L, 3L, 4L)));
    tables.put("products", Map.of("product_id", List.of(1L, 2L, 3L, 4L, 5L)));
    tables.put("stock", stock);
    // Product 5 has no stock entry and null no product: no shop counted them.
    tables.put("sales", linkedSales(sales(Map.of("product_id", saleProduct)), "product_id", Set.of(1L, 2L, 3L, 4L)));
    return new Shape(tables, Map.of("shops", "shop_id", "products", "product_id", "sales", "sale_id"),
        List.of(new Relationship("sales", "product_id", "products", "product_id"),
            new Relationship("stock", "product_id", "products", "product_id"),
            new Relationship("stock", "shop_id", "shops", "shop_id")),
        "shops.shop_id", List.of(1L, 2L, 3L, 4L), shop -> {
          Set<Object> products = new HashSet<>();
          for (int s = 0; s < stockShop.size(); s++)
            if (shop.equals(stockShop.get(s)) && stockProduct.get(s) != null) products.add(stockProduct.get(s));
          Set<Integer> out = new TreeSet<>();
          for (int i = 0; i < SALES; i++) {
            Object product = saleProduct.get(i % saleProduct.size());
            if (product != null && products.contains(product)) out.add(i);
          }
          return out;
        });
  }

  static Schema schema(Shape shape) {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        shape.tables().forEach((name, table) -> tables.put(name, arrow(allocator, table)));
        return keyed(Schema.fromData(tables), shape);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** {@code shape}'s keys, time and links on {@code schema}; a table it gives no key keeps none. */
  static Schema keyed(Schema schema, Shape shape) {
    for (String name : shape.tables().keySet()) {
      String key = shape.keys().get(name);
      schema = key == null ? schema.withoutPrimaryKey(name) : schema.withPrimaryKey(name, key);
    }
    return schema.withTimeColumn("sales", "at").withRelationships(shape.links());
  }

  /** {@code shape}'s tables written to a new in-memory DuckDB or SQLite database; a time is text on SQLite. */
  static Connection database(String provider, Shape shape) throws Exception {
    boolean duckdb = provider.equals("duckdb");
    Connection connection = DriverManager.getConnection(duckdb ? "jdbc:duckdb:" : "jdbc:sqlite::memory:");
    try {
      for (var table : shape.tables().entrySet()) {
        List<String> names = new ArrayList<>(table.getValue().keySet());
        List<String> types = new ArrayList<>();
        for (String name : names) {
          Object sample = table.getValue().get(name).stream().filter(Objects::nonNull).findFirst().orElseThrow();
          types.add('"' + name + "\" " + (sample instanceof Integer ? (duckdb ? "TIMESTAMP" : "TEXT")
              : sample instanceof Double ? "DOUBLE" : sample instanceof String ? "TEXT" : "BIGINT"));
        }
        try (Statement sql = connection.createStatement()) {
          sql.execute("CREATE TABLE \"" + table.getKey() + "\" (" + String.join(", ", types) + ")");
        }
        String marks = String.join(", ", Collections.nCopies(names.size(), "?"));
        try (PreparedStatement insert =
            connection.prepareStatement("INSERT INTO \"" + table.getKey() + "\" VALUES (" + marks + ")")) {
          int rows = table.getValue().get(names.get(0)).size();
          for (int row = 0; row < rows; row++) {
            for (int column = 0; column < names.size(); column++) {
              Object value = table.getValue().get(names.get(column)).get(row);
              insert.setObject(column + 1,
                  value instanceof Integer days ? ANCHOR.plusDays(days) + " 00:00:00" : value);
            }
            insert.executeUpdate();
          }
        }
      }
      return connection;
    } catch (Exception error) {
      connection.close();
      throw error;
    }
  }

  /** {@code shape}'s labels checked on {@code provider}: frames, DuckDB or SQLite. */
  static void assertLabelsAreTheRowsJoinedOnce(Shape shape, String provider) throws Exception {
    if (provider.equals("frames")) {
      assertLabelsAreTheRowsJoinedOnce(shape, schema(shape));
      return;
    }
    try (Connection connection = database(provider, shape)) {
      Source source = provider.equals("duckdb") ? DuckDbSource.of(connection) : SqliteSource.of(connection);
      assertLabelsAreTheRowsJoinedOnce(shape, keyed(Schema.fromSource(source), shape));
    }
  }

  static void assertLabelsAreTheRowsJoinedOnce(Shape shape) throws Exception {
    assertLabelsAreTheRowsJoinedOnce(shape, schema(shape));
  }

  static void assertLabelsAreTheRowsJoinedOnce(Shape shape, Schema schema) throws Exception {
    for (String name : shape.tables().keySet())
      assertEquals(shape.keys().containsKey(name) ? List.of(shape.keys().get(name)) : List.of(),
          schema.table(name).primaryKey(), name);
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    Request request;
    try {
      request = PredictiveQuery.parse("PREDICT SUM(sales.amount, 0, 30, days) FOR EACH " + shape.entity())
          .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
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

  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb", "sqlite"})
  void aBridgeWithNoKeyIsJoinedByItsLinks(String provider) throws Exception {
    assertLabelsAreTheRowsJoinedOnce(manyToMany(false), provider);
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb", "sqlite"})
  void twoTurnsThroughAChildWithNoKeyJoinItByItsLinks(String provider) throws Exception {
    assertLabelsAreTheRowsJoinedOnce(twoTurnsThroughAKeylessChild(), provider);
  }
}
