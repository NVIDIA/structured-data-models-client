// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.provider.DataRequest;
import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDateTime;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Each paid order counts only its own items, with both windows at the example's cutoff. */
class NestedCountFiltersTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);
  static final String OPEN = "-INF, 0";
  static final String MONTH = "-30, 0, days";
  static final List<String> NAMES = List.of("Customers", "Sales", "Orders", "OrderItems");

  static void fixture(Connection db) throws Exception {
    try (var sql = db.createStatement()) {
      sql.execute("CREATE TABLE Customers AS SELECT i CustomerKey FROM range(10) t(i)");
      sql.execute("CREATE TABLE Sales AS SELECT row_number() OVER () SaleKey, i CustomerKey, "
          + "TIMESTAMP '2024-03-01' + day * INTERVAL '1 day' PurchasedAt, (i+1)*10.0 Amount "
          + "FROM range(10) t(i) CROSS JOIN (VALUES (-60),(10),(60)) d(day)");
      // Customer 0 splits paid and product X across different orders. Customer 1's
      // two X items belong to one order; customer 2 has two separate matching orders.
      sql.execute("CREATE TABLE Orders AS SELECT OrderKey, CustomerKey, Status, "
          + "make_timestamp(epoch_us(TIMESTAMP '2024-03-01') + micros) OrderDate FROM (VALUES "
          + "(10,0,'paid',-864000000000),(11,0,'open',-864000000000),"
          + "(12,1,'paid',-864000000000),(13,2,'paid',-864000000000),"
          + "(14,2,'paid',-864000000000),(15,3,'paid',-864000000000),"
          + "(16,4,'open',-864000000000),(17,5,'paid',0),"
          + "(18,6,'paid',-864000000000),(19,7,'paid',1),"
          + "(20,8,'paid',-7776000000000)) t(OrderKey,CustomerKey,Status,micros)");
      // Items arrive after their orders. Using an order's date as the inner cutoff
      // would lose them. Exact-cutoff rows count; a future item/order must wait.
      sql.execute("CREATE TABLE OrderItems AS SELECT ItemKey, OrderKey, ProductKey, "
          + "make_timestamp(epoch_us(TIMESTAMP '2024-03-01') + micros) ItemDate FROM (VALUES "
          + "(0,10,'Y',-432000000000),(1,11,'X',-432000000000),"
          + "(2,12,'X',-432000000000),(3,12,'X',-432000000000),"
          + "(4,13,'X',-432000000000),(5,14,'X',-432000000000),"
          + "(6,16,'X',-432000000000),(7,17,'X',0),(8,18,'X',1),"
          + "(9,19,'X',0),(10,20,'X',-7776000000000),(11,NULL,'X',0)) "
          + "t(ItemKey,OrderKey,ProductKey,micros)");
    }
  }

  static Schema configure(Schema schema) {
    return schema.withPrimaryKey("Customers", "CustomerKey").withPrimaryKey("Sales", "SaleKey")
        .withPrimaryKey("Orders", "OrderKey").withPrimaryKey("OrderItems", "ItemKey")
        .withTimeColumn("Sales", "PurchasedAt").withTimeColumn("Orders", "OrderDate")
        .withTimeColumn("OrderItems", "ItemDate")
        .withRelationships(List.of(
            new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey"),
            new Relationship("Orders", "CustomerKey", "Customers", "CustomerKey"),
            new Relationship("OrderItems", "OrderKey", "Orders", "OrderKey")));
  }

  static String query(String innerWindow, String items, String outerWindow, String orders) {
    return "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey WHERE "
        + "COUNT(Orders.* WHERE Orders.Status = 'paid' AND "
        + "COUNT(OrderItems.* WHERE OrderItems.ProductKey = 'X', " + innerWindow + ") "
        + items + ", " + outerWindow + ") " + orders;
  }

  static void assertLabels(Schema schema, String query, LocalDateTime at, Map<Long, Double> expected) {
    try (Table labels = PredictiveQuery.parse(query).labels(schema,
        LabelsOptions.builder(100).anchorTime(at).build());
        var ids = labels.getVectorCopy(0); var targets = labels.getVectorCopy(2)) {
      Map<Long, Double> actual = new LinkedHashMap<>();
      for (int row = 0; row < labels.getRowCount(); row++) {
        actual.put(((Number) ids.getObject(row)).longValue(),
            ((Number) targets.getObject(row)).doubleValue());
      }
      assertEquals(expected.size(), labels.getRowCount(), query);
      assertEquals(expected, actual, query + " at " + at);
    }
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "custom", "partial", "duckdb"})
  void nestedCountsKeepOrderCorrelationAndBothExampleCutoffs(String route) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var allocator = new RootAllocator()) {
      fixture(db);
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        if (!route.equals("duckdb")) for (String name : NAMES) tables.put(name, Readers.readTable(db, name, allocator));
        try (var source = route.equals("custom") || route.equals("partial")
            ? new GeneratedCasesTest.TablesSource(tables, route.equals("partial")) : null) {
          Schema schema = configure(route.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(db))
              : source == null ? Schema.fromData(tables) : Schema.fromSource(source));
          assertLabels(schema, query(OPEN, "> 0", OPEN, "> 0"), ANCHOR,
              Map.of(1L, 20.0, 2L, 30.0, 5L, 60.0, 8L, 90.0));
          assertLabels(schema, query(OPEN, "> 0", OPEN, "> 1"), ANCHOR, Map.of(2L, 30.0));
          assertLabels(schema, query(OPEN, "> 1", OPEN, "> 0"), ANCHOR, Map.of(1L, 20.0));
          assertLabels(schema, query(OPEN, "= 0", OPEN, "> 0"), ANCHOR,
              Map.of(0L, 10.0, 3L, 40.0, 6L, 70.0));
          assertLabels(schema, query(OPEN, "> 0", OPEN, "> 0"), ANCHOR.plusNanos(1000),
              Map.of(1L, 20.0, 2L, 30.0, 5L, 60.0, 6L, 70.0, 7L, 80.0, 8L, 90.0));
          assertLabels(schema, query(MONTH, "> 0", OPEN, "> 0"), ANCHOR,
              Map.of(1L, 20.0, 2L, 30.0, 5L, 60.0));
          assertLabels(schema, query(OPEN, "> 0", MONTH, "> 0"), ANCHOR,
              Map.of(1L, 20.0, 2L, 30.0, 5L, 60.0));
          if (source != null) {
            assertTrue(source.requests.stream().anyMatch(r -> r instanceof DataRequest.Scan));
            if (route.equals("partial")) assertTrue(source.requests.stream()
                .anyMatch(r -> r instanceof DataRequest.Preview));
          }
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }
}
