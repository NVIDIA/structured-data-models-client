// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.RelationalTest.map;

import java.sql.DriverManager;
import java.time.LocalDate;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class ParentTimeAvailabilityTest {
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb", "partial"})
  void undatedItemsUseTheirParentClockBeforeTheNeighborLimit(String route) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var allocator = new RootAllocator()) {
      try (var sql = db.createStatement()) {
        sql.execute("CREATE TABLE products AS SELECT i product_id, i score FROM range(40) t(i)");
        sql.execute("CREATE TABLE orders AS SELECT order_id, CAST(placed AS TIMESTAMP) placed FROM "
            + "(VALUES (0,'2024-07-01'),(1,'2024-05-01'),(2,NULL),(3,'2024-04-01')) t(order_id,placed)");
        sql.execute("CREATE TABLE items AS SELECT product_id*5+marker item_id, product_id, order_id, marker "
            + "FROM products CROSS JOIN (VALUES (0,0),(1,1),(2,2),(99,3),(3,4)) t(order_id,marker)");
      }
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        if (!route.equals("duckdb")) for (String name : List.of("products", "orders", "items"))
          tables.put(name, Readers.readTable(db, name, allocator));
        try (var source = route.equals("partial") ? new GeneratedCasesTest.TablesSource(tables, true) : null) {
          Schema schema = (route.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(db))
              : source == null ? Schema.fromData(tables) : Schema.fromSource(source))
              .withPrimaryKey("products", "product_id").withPrimaryKey("orders", "order_id")
              .withPrimaryKey("items", "item_id").withTimeColumn("orders", "placed")
              .withRelationships(List.of(new Relationship("items", "product_id", "products", "product_id"),
                  new Relationship("items", "order_id", "orders", "order_id")));
          Request request = PredictiveQuery.parse("PREDICT products.score FOR EACH products.product_id")
              .materialize(schema, MaterializeOptions.builder().indices(0L, 1L).numContextSamples(8)
                  .anchorTime(LocalDate.of(2024, 6, 1)).randomSeed(7).option("num_hops", 2)
                  .option("num_neighbors", List.of(2, 2)).option("exclude_cols_dict", Map.of("orders", List.of("placed"))).build());
          var payload = RelationalTest.payload(request, 0);
          for (String half : List.of("context", "predict")) {
            var related = map(map(payload.get(half)).get("related_tables"));
            var items = map(related.get("items"));
            var columns = (List<?>) items.get("columns");
            Map<Object, Set<Integer>> markers = new LinkedHashMap<>();
            for (Object value : (List<?>) items.get("rows")) {
              var row = (List<?>) value;
              markers.computeIfAbsent(row.get(columns.indexOf("instance_id")), key -> new TreeSet<>())
                  .add(((Number) row.get(columns.indexOf("marker"))).intValue());
            }
            assertFalse(markers.isEmpty());
            markers.values().forEach(values -> assertEquals(Set.of(1, 4), values));
            assertFalse(((List<?>) map(related.get("orders")).get("columns")).contains("placed"));
          }
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }
}
