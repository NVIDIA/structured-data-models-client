// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import java.util.List;
import org.junit.jupiter.api.Test;

/** A relationship may point at a column declared unique, as at the key, and at nothing else. */
class UniqueRelationshipTest {
  static final Relationship LINK = new Relationship("sales", "code", "products", "code");

  static Request materialize(Schema schema) {
    return PredictiveQuery.parse("PREDICT products.price FOR EACH products.product_id")
        .materialize(schema, MaterializeOptions.builder().indices(List.of(100, 101)).build());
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
