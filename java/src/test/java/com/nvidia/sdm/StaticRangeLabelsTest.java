// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.DriverManager;
import java.time.LocalDateTime;
import java.time.ZonedDateTime;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class StaticRangeLabelsTest {
  static StaticRangeTarget.Builder rangeBuilder(
      StaticRangeTarget.Bounds bounds, StaticRangeTarget.Overlap overlap) {
    return StaticRangeTarget.builder()
        .entity("Promotions", "ProductKey", "Start", "End")
        .events("Sales", "ProductKey", "Amount", "SoldAt")
        .bounds(bounds).overlap(overlap).timezone("UTC");
  }

  static StaticRangeTarget target(StaticRangeTarget.Overlap overlap) {
    return StaticRangeTarget.builder()
        .entity("Promotions", "ProductKey", "Start", "End")
        .events("Sales", "ProductKey", "Amount", "SoldAt")
        .bounds(StaticRangeTarget.Bounds.BOTH).overlap(overlap).timezone("UTC")
        .observedBetween(LocalDateTime.parse("2024-02-01T00:00:00"),
            LocalDateTime.parse("2024-03-31T23:59:59")).build();
  }

  static Map<Long, Double> totals(Table table) {
    Map<Long, Double> result = new TreeMap<>();
    try (var ids = table.getVectorCopy(0); var values = table.getVectorCopy(2)) {
      for (int row = 0; row < table.getRowCount(); row++)
        assertNull(result.put(((Number) ids.getObject(row)).longValue(),
            ((Number) values.getObject(row)).doubleValue()));
    }
    return result;
  }

  /**
   * Explicit ranges feed static predictions with no realized outcome in their inputs.
   *
   * <p>Assumptions: promotions and sales each point at their product; a link at the repeating
   * {@code Promotions.ProductKey} is refused as the schema is built.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb", "custom", "partial"})
  void explicitRangesFeedStaticPredictionsWithoutRealizedOutcomes(String backend) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:");
        var sql = db.createStatement(); var allocator = new RootAllocator()) {
      sql.execute("CREATE TABLE Promotions(PromotionKey BIGINT, ProductKey BIGINT, Start DATE, \"End\" DATE)");
      sql.execute("INSERT INTO Promotions VALUES (1,10,'2024-03-01','2024-03-07'),"
          + "(2,20,'2024-03-01','2024-03-07'),(3,10,'2024-04-01','2024-04-07')");
      sql.execute("CREATE TABLE Sales(SaleKey BIGINT, ProductKey BIGINT, Amount BIGINT, SoldAt TIMESTAMP)");
      sql.execute("INSERT INTO Sales VALUES (101,10,5,'2024-03-01 12:00:00'),"
          + "(102,10,5,'2024-03-03 12:00:00'),(103,10,10,'2024-03-07 23:59:00'),"
          + "(104,10,7,'2024-03-08 00:00:00'),(105,10,999,'2024-04-02 00:00:00')");
      sql.execute("CREATE TABLE Products AS SELECT * FROM (VALUES (10::BIGINT), (20::BIGINT)) t(ProductKey)");
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("Promotions", "Sales", "Products")) tables.put(name, Readers.readTable(db, name, allocator));
        Source source = backend.equals("duckdb") ? DuckDbSource.of(db)
            : backend.equals("frames") ? null : new GeneratedCasesTest.TablesSource(tables, backend.equals("partial"));
        Schema keyed = (source == null ? Schema.fromData(tables) : Schema.fromSource(source))
            .withPrimaryKey("Promotions", "PromotionKey").withPrimaryKey("Sales", "SaleKey")
            .withPrimaryKey("Products", "ProductKey")
            .withoutTimeColumn("Promotions").withTimeColumn("Sales", "SoldAt");
        // Promotions.ProductKey repeats, so a link cannot point at it; both point at the product.
        var repeated = assertThrows(StructuredDataException.class, () -> keyed.withRelationships(
            List.of(new Relationship("Sales", "ProductKey", "Promotions", "ProductKey"))));
        assertEquals("not_the_key", repeated.details().get("reason"), repeated.getMessage());
        Schema schema = keyed.withRelationships(List.of(
            new Relationship("Promotions", "ProductKey", "Products", "ProductKey"),
            new Relationship("Sales", "ProductKey", "Products", "ProductKey")));
        try (Table context = schema.staticRangeLabels(target(StaticRangeTarget.Overlap.EACH));
            Table prediction = CustomExamplesTest.arrow(allocator,
                Map.of("columns", List.of("ENTITY", "ANCHOR_TIMESTAMP"),
                    "rows", List.of(List.of(3, "2024-04-01"))), "")) {
          assertEquals(Map.of(1L, 20.0, 2L, 0.0), totals(context));
          Request request = schema.materializeExamples(
              new RelationalTask(RelationalTask.Kind.REGRESSION, "Promotions", null, null, null),
              context, prediction, ExamplesOptions.builder().numNeighbors(List.of(32)).build());
          var payload = CustomExamplesTest.payload(request, 0);
          var instance = CustomExamplesTest.instance(payload, "context");
          var ids = CustomExamplesTest.column(instance, "__kumo_entity_ref_0");
          var values = CustomExamplesTest.column(instance, "TARGET");
          Map<Long, Double> targets = new TreeMap<>();
          for (int row = 0; row < ids.size(); row++)
            assertNull(targets.put(((Number) ids.get(row)).longValue(),
                ((Number) values.get(row)).doubleValue()));
          assertEquals(Map.of(1L, 20.0, 2L, 0.0), targets);
          assertFalse(CustomExamplesTest.object(payload.get("inference")).get("use_prediction_time").equals(true));
          var related = CustomExamplesTest.object(CustomExamplesTest.object(payload.get("context")).get("related_tables"));
          if (related.containsKey("Sales"))
            assertTrue(CustomExamplesTest.rows(CustomExamplesTest.object(related.get("Sales"))).isEmpty());
        } finally {
          if (source instanceof GeneratedCasesTest.TablesSource custom) custom.close();
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb", "partial"})
  void boundsAndZonedCoverageControlExactTotalsAndOverlapRefusal(String backend) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:");
        var sql = db.createStatement(); var allocator = new RootAllocator()) {
      sql.execute("CREATE TABLE Promotions(PromotionKey BIGINT, ProductKey BIGINT, Start TIMESTAMP, \"End\" TIMESTAMP)");
      sql.execute("INSERT INTO Promotions VALUES (1,10,'2024-03-01','2024-03-08'),"
          + "(2,20,'2024-03-01','2024-03-08'),(3,10,'2024-03-07','2024-03-09')");
      sql.execute("CREATE TABLE Sales(SaleKey BIGINT, ProductKey BIGINT, Amount BIGINT, SoldAt TIMESTAMP)");
      sql.execute("INSERT INTO Sales VALUES (101,10,5,'2024-03-01'),"
          + "(102,10,5,'2024-03-03'),(103,10,8,'2024-03-07'),(104,10,7,'2024-03-08')");
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("Promotions", "Sales"))
          tables.put(name, Readers.readTable(db, name, allocator));
        Source source = backend.equals("duckdb") ? DuckDbSource.of(db)
            : backend.equals("frames") ? null : new GeneratedCasesTest.TablesSource(tables, true);
        Schema schema = (source == null ? Schema.fromData(tables) : Schema.fromSource(source))
            .withPrimaryKey("Promotions", "PromotionKey").withPrimaryKey("Sales", "SaleKey")
            .withoutTimeColumn("Promotions").withTimeColumn("Sales", "SoldAt");
        try {
          Map<StaticRangeTarget.Bounds, Map<Long, Double>> wanted = Map.of(
              StaticRangeTarget.Bounds.BOTH, Map.of(1L, 25.0, 2L, 0.0, 3L, 15.0),
              StaticRangeTarget.Bounds.LEFT, Map.of(1L, 18.0, 2L, 0.0, 3L, 15.0),
              StaticRangeTarget.Bounds.RIGHT, Map.of(1L, 20.0, 2L, 0.0, 3L, 7.0),
              StaticRangeTarget.Bounds.NEITHER, Map.of(1L, 13.0, 2L, 0.0, 3L, 7.0));
          // +01:00 makes midnight UTC covered. Dropping the offset would
          // wrongly classify the first two periods as incomplete.
          var start = ZonedDateTime.parse("2024-03-01T01:00:00+01:00");
          var end = ZonedDateTime.parse("2024-03-09T01:00:00+01:00");
          for (var bounds : StaticRangeTarget.Bounds.values()) {
            try (Table labels = schema.staticRangeLabels(rangeBuilder(bounds,
                StaticRangeTarget.Overlap.EACH).observedBetween(start, end).build())) {
              assertEquals(wanted.get(bounds), totals(labels), bounds.name());
            }
          }
          var error = assertThrows(StructuredDataException.class, () -> schema.staticRangeLabels(
              rangeBuilder(StaticRangeTarget.Bounds.BOTH, StaticRangeTarget.Overlap.REJECT)
                  .observedBetween(start, end).build()));
          assertTrue(error.getMessage().toLowerCase(Locale.ROOT).contains("overlap"));
        } finally {
          if (source instanceof GeneratedCasesTest.TablesSource custom) custom.close();
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }
}
