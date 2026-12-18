// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.DriverManager;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class LabelArithmeticTest {
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb", "partial"})
  void labelsPreserveMissingValuesAndExactTotalsAcrossTheBoundary(String route) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var allocator = new RootAllocator()) {
      try (var sql = db.createStatement()) {
        sql.execute("CREATE TABLE Customers AS SELECT i CustomerKey FROM range(3) t(i)");
        sql.execute("CREATE TABLE Sales AS SELECT row_number() OVER () SaleKey, CustomerKey, "
            + "CAST(Amount AS BIGINT) Amount, Channel, TIMESTAMP '2024-03-10' PurchasedAt, "
            + "CASE WHEN CustomerKey=0 THEN 3.4028234663852886e38 ELSE 1.0 END WideAmount "
            + "FROM (VALUES (0,9223372036854775807,'web'),(0,9223372036854775807,'store'),"
            + "(1,9223372036854775807,NULL),(1,7,'web'),(1,9223372036854775807,'store'),"
            + "(1,-9223372036854775807,''),(1,-9223372036854775807,'web'),(2,NULL,NULL)) "
            + "t(CustomerKey,Amount,Channel)");
        sql.execute("INSERT INTO Sales VALUES (9,2,NULL,NULL,TIMESTAMP '2024-01-01',0.0),"
            + "(10,2,NULL,NULL,TIMESTAMP '2024-06-01',0.0)");
      }
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        if (!route.equals("duckdb")) for (String name : List.of("Customers", "Sales"))
          tables.put(name, Readers.readTable(db, name, allocator));
        try (var source = route.equals("partial") ? new GeneratedCasesTest.TablesSource(tables, true) : null) {
          Schema schema = (route.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(db))
              : source == null ? Schema.fromData(tables) : Schema.fromSource(source))
              .withPrimaryKey("Customers", "CustomerKey").withPrimaryKey("Sales", "SaleKey")
              .withTimeColumn("Sales", "PurchasedAt")
              .withRelationships(List.of(new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey")));
          String suffix = ", 0, 30, days) FOR EACH Customers.CustomerKey";
          NestedCountFiltersTest.assertLabels(schema, "PREDICT SUM(Sales.Amount" + suffix,
              NestedCountFiltersTest.ANCHOR, Map.of(0L, 18446744073709551616.0, 1L, 7.0, 2L, 0.0));
          for (String condition : List.of("Sales.Channel != 'web'",
              "Sales.Channel IS NOT NULL AND Sales.Channel != 'web'")) {
            NestedCountFiltersTest.assertLabels(schema, "PREDICT COUNT(Sales.* WHERE " + condition + suffix,
                NestedCountFiltersTest.ANCHOR, Map.of(0L, 1.0, 1L, 2.0, 2L, 0.0));
          }
          for (String condition : List.of("NOT (Sales.Channel = 'web')",
              "Sales.Channel IS NULL OR Sales.Channel != 'web'")) {
            NestedCountFiltersTest.assertLabels(schema, "PREDICT COUNT(Sales.* WHERE " + condition + suffix,
                NestedCountFiltersTest.ANCHOR, Map.of(0L, 1.0, 1L, 3.0, 2L, 1.0));
          }
          for (String condition : List.of("Sales.Channel CONTAINS 'web'", "Sales.Channel LIKE '%web%'",
              "Sales.Channel STARTS WITH 'we'", "Sales.Channel ENDS WITH 'eb'")) {
            NestedCountFiltersTest.assertLabels(schema, "PREDICT COUNT(Sales.* WHERE " + condition + suffix,
                NestedCountFiltersTest.ANCHOR, Map.of(0L, 1.0, 1L, 2.0, 2L, 0.0));
          }
          for (String condition : List.of("Sales.Channel CONTAINS 'WEB'", "Sales.Channel CONTAINS '雪'")) {
            NestedCountFiltersTest.assertLabels(schema, "PREDICT COUNT(Sales.* WHERE " + condition + suffix,
                NestedCountFiltersTest.ANCHOR, Map.of(0L, 0.0, 1L, 0.0, 2L, 0.0));
          }
          var mismatch = assertThrows(StructuredDataException.class,
              () -> PredictiveQuery.parse("PREDICT COUNT(Sales.* WHERE Sales.Amount = '7'" + suffix)
                  .labels(schema, LabelsOptions.builder(100).anchorTime(NestedCountFiltersTest.ANCHOR).build()));
          assertEquals("INVALID_REQUEST", mismatch.code());
          assertEquals("PQL_TYPE_CONSTANT_MISMATCH", mismatch.details().get("reason"));
          assertTrue(mismatch.getMessage().contains("Sales.Amount = 7"));
          assertTrue(mismatch.details().get("remedies").toString().contains("Sales.Amount = 7"));
          NestedCountFiltersTest.assertLabels(schema, "PREDICT COUNT(Sales.* WHERE Sales.Amount = 7" + suffix,
              NestedCountFiltersTest.ANCHOR, Map.of(0L, 0.0, 1L, 1.0, 2L, 0.0));
          var notices = AmbiguousLinksTest.warningsOf("FILTER_CHOSE_EXAMPLES", () -> {
              NestedCountFiltersTest.assertLabels(schema,
                  "PREDICT COUNT(Sales.*" + suffix + " WHERE NOT (Sales.Channel = 'web')",
                  java.time.LocalDateTime.of(2024, 3, 31, 0, 0), Map.of(2L, 0.0));
              return null;
          });
          assertEquals(1, notices.size());
          assertTrue(notices.get(0).contains("NOT (COUNT("), notices.toString());
          var error = assertThrows(StructuredDataException.class,
              () -> PredictiveQuery.parse("PREDICT SUM(Sales.WideAmount" + suffix).labels(schema,
                  LabelsOptions.builder(100).anchorTime(NestedCountFiltersTest.ANCHOR).build()));
          assertTrue(error.getMessage().contains("SUM"), error.getMessage());
          assertTrue(error.getMessage().contains("float32"), error.getMessage());
          assertTrue(error.getMessage().contains("rescale"), error.getMessage());
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }
}
