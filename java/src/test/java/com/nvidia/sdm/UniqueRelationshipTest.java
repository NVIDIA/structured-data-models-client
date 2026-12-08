// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import java.util.List;
import org.junit.jupiter.api.Test;

class UniqueRelationshipTest {
  static final Relationship LINK = new Relationship("sales", "code", "products", "code");

  static Request materialize(Schema schema) {
    return PredictiveQuery.parse("PREDICT products.price FOR EACH products.product_id")
        .materialize(schema, MaterializeOptions.builder().indices(List.of(100, 101)).build());
  }

  @Test void validatesCurrentRowsAndPreservesExplicitPolicy() throws Exception {
    try (var connection = java.sql.DriverManager.getConnection("jdbc:duckdb:");
        var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE products AS SELECT i + 100 AS product_id, i AS code, i * 1.5 AS price FROM range(30) t(i)");
      statement.execute("CREATE TABLE sales AS SELECT i AS sale_id, i % 30 AS code FROM range(180) t(i)");
      Schema original = Schema.fromSource(DuckDbSource.of(connection))
          .withPrimaryKey("products", "product_id").withPrimaryKey("sales", "sale_id")
          .withRelationships(List.of(LINK));
      Schema strict = original.withUniqueRelationship(LINK);
      assertNotNull(materialize(strict));
      assertEquals(List.of("product_id"), strict.table("products").primaryKey());
      statement.execute("UPDATE sales SET code = 999 WHERE sale_id = 0");
      assertTrue(assertThrows(StructuredDataException.class, () -> materialize(strict))
          .getMessage().contains("1 unmatched"));
      Schema allowed = strict.withUniqueRelationship(LINK, true);
      assertNotNull(materialize(allowed));
      assertNotNull(materialize(original));
      statement.execute("UPDATE products SET code = 0 WHERE product_id = 101");
      assertTrue(assertThrows(StructuredDataException.class, () -> materialize(allowed))
          .getMessage().contains("more than one row"));
      assertNotNull(materialize(strict.withoutRelationship(LINK).withRelationship(LINK)));
    }
  }

  @Test void frameSnapshotRetainsConstraintAndRejectsInvalidDeclaration() throws Exception {
    Schema original = SchemaRefinementTest.schema(true);
    Schema strict = original.withUniqueRelationship(SchemaRefinementTest.LINK);
    var bytes = new java.io.ByteArrayOutputStream();
    strict.writeTo(bytes);
    Schema restored = Schema.readFrom(new java.io.ByteArrayInputStream(bytes.toByteArray()));
    assertEquals(strict.linkOrigins(), restored.linkOrigins());
    assertNotNull(PredictiveQuery.parse("PREDICT customers.value FOR EACH customers.customer_id")
        .materialize(restored, MaterializeOptions.builder().indices(List.of(0, 1)).build()));
    assertEquals("INVALID_REQUEST", assertThrows(StructuredDataException.class,
        () -> original.withUniqueRelationship(null)).code());
  }
}
