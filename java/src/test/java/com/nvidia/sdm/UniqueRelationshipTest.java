// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import java.sql.Connection;
import java.sql.DriverManager;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** A relationship may point at a column declared unique, as at the key, and at nothing else. */
class UniqueRelationshipTest {
  static final Relationship LINK = new Relationship("sales", "code", "products", "code");
  /** Each product's sales in the window, reached by their code. */
  static final String SUM = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH products.product_id";

  static Request materialize(Schema schema) {
    return PredictiveQuery.parse("PREDICT products.price FOR EACH products.product_id")
        .materialize(schema, MaterializeOptions.builder().indices(List.of(100, 101)).build());
  }

  /**
   * 30 products, 100 to 129, product 100 + i holding code i; 180 sales, sale r naming code r % 30
   * and spending [2, 3, 5, 7, 11, 13][r % 6], 30 a day on Dec 1, Jan 30, Mar 1, Mar 2, Mar 31 and
   * Apr 1.
   */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE products AS SELECT (i + 100)::BIGINT AS product_id, i::BIGINT AS code "
          + "FROM range(30) t(i)");
      statement.execute("CREATE TABLE sales AS SELECT i::BIGINT AS sale_id, (i % 30)::BIGINT AS code, "
          + "([2, 3, 5, 7, 11, 13][i % 6 + 1])::DOUBLE AS amount, (['2023-12-01', '2024-01-30', "
          + "'2024-03-01', '2024-03-02', '2024-03-31', '2024-04-01'][i // 30 + 1])::TIMESTAMP AS at "
          + "FROM range(180) t(i)");
    }
    return connection;
  }

  /**
   * Each product's total at {@link PartialSourceJourneyTest#ANCHOR}, Mar 1. The window (Mar 1,
   * Mar 31] holds sales 90 to 149, so code i has two of them, 90 + i and 120 + i, each spending
   * [2, 3, 5, 7, 11, 13][i % 6].
   */
  static Map<Long, Double> expected() {
    double[] spent = {2, 3, 5, 7, 11, 13};
    Map<Long, Double> totals = new TreeMap<>();
    for (int i = 0; i < 30; i++) totals.put(100L + i, 2 * spent[i % 6]);
    return totals;
  }

  /** The shop's schema on {@code route}, its sales linked to products by their code, declared unique. */
  static Schema described(String route, Connection connection) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("products", "product_id").primaryKey("sales", "sale_id").timeColumn("sales", "at")
          .uniqueColumns("products", "code").relationships(List.of(LINK)).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("products", "sales")) tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("products", "product_id").withPrimaryKey("sales", "sale_id")
            .withTimeColumn("sales", "at").withUniqueColumns("products", "code").withRelationships(List.of(LINK));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /**
   * A sale with no code, or one naming no product, counts for nobody: every product keeps its label,
   * and the run reports the sale once, with its count.
   *
   * <p>Assumptions: sale 0, dated Dec 1, is outside the window, so {@link #expected} holds.
   */
  @ParameterizedTest
  @CsvSource(delimiter = '|', value = {"duckdb|NULL|sales.code: 1 row has no value.",
      "duckdb|999|sales.code: 1 row matches no row of products.code.", "frames|NULL|sales.code: 1 row has no value.",
      "frames|999|sales.code: 1 row matches no row of products.code."})
  void anUnlinkedSaleCountsForNobodyAndIsReported(String route, String code, String reported) throws Exception {
    try (Connection connection = shop(); var statement = connection.createStatement()) {
      statement.execute("UPDATE sales SET code = " + code + " WHERE sale_id = 0");
      var labelled = PartialSourceJourneyTest.Labelled.of(described(route, connection), SUM);
      assertEquals(expected(), labelled.numbers());
      assertEquals(List.of(reported), labelled.reports());
    }
  }

  /**
   * A link to an undeclared column is refused as the schema is built; declared unique, the link is
   * kept, survives being removed and added back, and the request runs while the codes are unique.
   * A repeated code stops the run, naming the column.
   *
   * <p>Assumptions: products 100-129 hold codes 0-29, one each; each code has six sales.
   */
  @Test void validatesCurrentRowsAndPreservesExplicitPolicy() throws Exception {
    try (var connection = java.sql.DriverManager.getConnection("jdbc:duckdb:");
        var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE products AS SELECT i + 100 AS product_id, i AS code, i * 1.5 AS price FROM range(30) t(i)");
      statement.execute("CREATE TABLE sales AS SELECT i AS sale_id, i % 30 AS code FROM range(180) t(i)");
      Schema keyed = Schema.fromSource(DuckDbSource.of(connection))
          .withPrimaryKey("products", "product_id").withPrimaryKey("sales", "sale_id");
      var undeclared = assertThrows(StructuredDataException.class, () -> keyed.withRelationships(List.of(LINK)));
      assertEquals("not_the_key", undeclared.details().get("reason"), undeclared.getMessage());
      Schema declared = keyed.withUniqueColumns("products", "code").withRelationships(List.of(LINK));
      assertEquals(List.of(LINK), declared.relationships());
      assertEquals(List.of("code"), declared.table("products").uniqueColumns());
      assertEquals(List.of("product_id"), declared.table("products").primaryKey());
      assertNotNull(materialize(declared));
      Schema relinked = declared.withoutRelationship(LINK).withRelationship(LINK);
      assertEquals(List.of(LINK), relinked.relationships());
      assertNotNull(materialize(relinked));
      statement.execute("UPDATE products SET code = 0 WHERE product_id = 101");
      var repeated = assertThrows(StructuredDataException.class, () -> materialize(declared));
      assertTrue(repeated.getMessage().contains("products.code"), repeated.getMessage());
    }
  }

  /**
   * In memory, a declaration survives a snapshot, the request still runs, and a declaration naming a
   * column the table does not hold is refused.
   *
   * <p>Assumptions: {@code orders.amount} holds a distinct value on every row.
   */
  @Test void frameSnapshotRetainsConstraintAndRejectsInvalidDeclaration() throws Exception {
    Schema original = SchemaRefinementTest.schema(true);
    Schema declared = original.withUniqueColumns("orders", "amount");
    assertEquals(List.of("amount"), declared.table("orders").uniqueColumns());
    assertEquals(List.of(), original.table("orders").uniqueColumns());
    var bytes = new java.io.ByteArrayOutputStream();
    declared.writeTo(bytes);
    Schema restored = Schema.readFrom(new java.io.ByteArrayInputStream(bytes.toByteArray()));
    assertEquals(List.of("amount"), restored.table("orders").uniqueColumns());
    assertEquals(declared.linkOrigins(), restored.linkOrigins());
    assertNotNull(PredictiveQuery.parse("PREDICT customers.value FOR EACH customers.customer_id")
        .materialize(restored, MaterializeOptions.builder().indices(List.of(0, 1)).build()));
    assertEquals("INVALID_REQUEST", assertThrows(StructuredDataException.class,
        () -> original.withUniqueColumns("orders", "absent")).code());
  }

  /**
   * A declaration given where the schema is described reaches the core, and an empty list clears it.
   *
   * <p>Assumptions: nothing links to {@code products.code}.
   */
  @Test void uniqueColumnsAreDeclaredWhereTheSchemaIsDescribedAndCleared() throws Exception {
    try (var connection = java.sql.DriverManager.getConnection("jdbc:duckdb:");
        var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE products AS SELECT i + 100 AS product_id, i AS code FROM range(3) t(i)");
      Schema declared = Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("products", "product_id").uniqueColumns("products", "code").build());
      assertEquals(List.of("code"), declared.table("products").uniqueColumns());
      assertEquals(List.of(), declared.withUniqueColumns("products").table("products").uniqueColumns());
      assertEquals(List.of("code"), declared.table("products").uniqueColumns());
    }
  }

  /**
   * Clearing a unique column a relationship points at is refused, and so is a database's own UNIQUE
   * constraint taken as a declaration: only the caller's declaration counts.
   *
   * <p>Assumptions: {@code products.code} carries a UNIQUE constraint in the database.
   */
  @Test void onlyTheCallersDeclarationLetsALinkPointAtAColumn() throws Exception {
    try (var connection = java.sql.DriverManager.getConnection("jdbc:duckdb:");
        var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE products (product_id BIGINT PRIMARY KEY, code BIGINT UNIQUE)");
      statement.execute("INSERT INTO products VALUES (100, 0), (101, 1)");
      statement.execute("CREATE TABLE sales (sale_id BIGINT PRIMARY KEY, code BIGINT)");
      statement.execute("INSERT INTO sales VALUES (0, 0), (1, 1)");
      var options = FromSourceOptions.builder().relationships(List.of(LINK));
      var constraint = assertThrows(StructuredDataException.class,
          () -> Schema.fromSource(DuckDbSource.of(connection), options.build()));
      assertEquals("not_the_key", constraint.details().get("reason"), constraint.getMessage());
      Schema declared = Schema.fromSource(DuckDbSource.of(connection),
          options.uniqueColumns("products", "code").build());
      assertEquals(List.of(LINK), declared.relationships());
      var cleared = assertThrows(StructuredDataException.class, () -> declared.withUniqueColumns("products"));
      assertEquals("not_the_key", cleared.details().get("reason"), cleared.getMessage());
      assertEquals(List.of("code"), declared.table("products").uniqueColumns());
    }
  }
}
