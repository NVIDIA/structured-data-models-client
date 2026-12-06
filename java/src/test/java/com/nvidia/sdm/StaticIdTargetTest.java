// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.RelationalTest.map;

import com.nvidia.sdm.internal.jdbc.ArrowColumns;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class StaticIdTargetTest {
  static Table table(RootAllocator allocator, List<String> names, List<List<Object>> values) {
    var schema = new org.apache.arrow.vector.types.pojo.Schema(names.stream()
        .map(name -> ArrowColumns.field(name, ArrowColumns.INT64, null)).toList());
    try (var root = ArrowColumns.batch(schema, values, allocator)) {
      return new Table(root.getFieldVectors());
    }
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "custom", "partial", "duckdb"})
  void categoryAnswersAndLinksAreHiddenAcrossBatches(String route) throws Exception {
    List<Object> ids = new ArrayList<>(), categories = new ArrayList<>(), prices = new ArrayList<>();
    for (int i = 0; i < 12; i++) {
      ids.add((long) i);
      Object category = null;
      if (i < 9) category = (long) (i % 3 + 1);
      else if (i == 9) category = 4L;
      categories.add(category);
      prices.add((long) (i + 10));
    }
    try (var allocator = new RootAllocator();
        var products = table(allocator, List.of("ProductKey", "CategoryKey", "Price"),
            List.of(ids, categories, prices));
        var groups = table(allocator, List.of("CategoryKey", "Feature"),
            List.of(List.of(1L, 2L, 3L, 4L), List.of(11L, 12L, 13L, 14L)));
        var source = (route.equals("custom") || route.equals("partial")) ? new GeneratedCasesTest.TablesSource(
            Map.of("Products", products, "Categories", groups), route.equals("partial")) : null;
        var sql = route.equals("duckdb") ? java.sql.DriverManager.getConnection("jdbc:duckdb:") : null) {
      Schema schema;
      if (sql != null) {
        try (var statement = sql.createStatement()) {
          statement.execute("CREATE TABLE Products AS SELECT i::BIGINT ProductKey, "
              + "CASE WHEN i < 9 THEN i % 3 + 1 WHEN i = 9 THEN 4 END::BIGINT CategoryKey, "
              + "(i + 10)::BIGINT Price FROM range(12) t(i)");
          statement.execute("CREATE TABLE Categories AS SELECT i::BIGINT CategoryKey, "
              + "(i + 10)::BIGINT Feature FROM range(1, 5) t(i)");
        }
        schema = Schema.fromSource(DuckDbSource.of(sql));
      } else {
        schema = source == null ? Schema.fromData(Map.of("Products", products, "Categories", groups))
            : Schema.fromSource(source);
      }
      schema = schema.withPrimaryKey("Products", "ProductKey").withPrimaryKey("Categories", "CategoryKey")
          .withRelationships(List.of(new Relationship("Products", "CategoryKey", "Categories", "CategoryKey")));
      Request request = PredictiveQuery.parse("PREDICT Products.CategoryKey FOR EACH Products.ProductKey")
          .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(List.of(9, 10, 11)).numContextSamples(20).option("rows_per_call", 1).build());
      assertEquals(3, request.predictRows());
      assertEquals(3, request.payloads().size());
      for (int i = 0; i < 3; i++) {
        var payload = RelationalTest.payload(request, i);
        var context = RelationalTest.instance(payload, "context");
        assertEquals(9, ((List<?>) context.get("rows")).size());
        for (String half : List.of("context", "predict")) {
          var related = map(map(payload.get(half)).get("related_tables"));
          assertFalse(((List<?>) map(related.get("Products")).get("columns")).contains("CategoryKey"));
          assertFalse(related.containsKey("Categories"));
        }
      }
      assertEquals(1, schema.relationships().size());
    }
  }
}
