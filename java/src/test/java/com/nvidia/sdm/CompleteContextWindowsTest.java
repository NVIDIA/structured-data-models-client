// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.sql.DriverManager;
import java.time.*;
import java.util.*;
import java.util.stream.Stream;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

class CompleteContextWindowsTest {
  static final String QUERY = "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey";
  static final Map<String, Object> COVERAGE = Map.of("Sales", List.of(List.of("2024-01-01", "2024-07-01")));
  static final Instant LATEST = Instant.parse("2024-06-01T00:00:00Z").minusNanos(1);

  static Stream<Arguments> sources() {
    return Stream.of("frames", "duckdb", "partial").flatMap(source ->
        Stream.of(false, true).map(zero -> Arguments.of(source, zero)));
  }

  @ParameterizedTest @MethodSource("sources")
  void completePeriodsKeepExactLabelsAndHistoricalInputs(String source, boolean zeroJune) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var allocator = new RootAllocator()) {
      try (var sql = db.createStatement()) {
        sql.execute("CREATE TABLE Customers AS SELECT i::BIGINT CustomerKey FROM range(24) t(i)");
        sql.execute("CREATE TABLE Sales AS SELECT row_number() OVER () SaleKey, i::BIGINT CustomerKey, "
            + "event_time::TIMESTAMP PurchasedAt, ((i+1)*amount)::DOUBLE Amount FROM range(24) t(i) CROSS JOIN "
            + "(VALUES ('2024-01-01',1),('2024-05-01',2),('2024-05-30',3),('2024-06-01',2),"
            + "('2024-06-15',3),('2024-06-30 12:00:00',5),('2024-07-01',100),('2024-07-05',200)) d(event_time,amount)");
        if (zeroJune) sql.execute("DELETE FROM Sales WHERE PurchasedAt >= TIMESTAMP '2024-06-01' AND PurchasedAt < TIMESTAMP '2024-07-01'");
      }
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        if (!source.equals("duckdb")) for (String name : List.of("Customers", "Sales"))
          tables.put(name, Readers.readTable(db, name, allocator));
        try (var partial = source.equals("partial") ? new GeneratedCasesTest.TablesSource(tables, true) : null) {
          var options = FromSourceOptions.builder().primaryKey("Customers", "CustomerKey").primaryKey("Sales", "SaleKey").build();
          Schema schema = (source.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(db), options)
              : partial != null ? Schema.fromSource(partial, options) : Schema.fromData(tables))
              .withPrimaryKey("Customers", "CustomerKey").withPrimaryKey("Sales", "SaleKey")
              .withTimeColumn("Sales", "PurchasedAt")
              .withRelationships(List.of(new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey")));
          var query = PredictiveQuery.parse(QUERY);
          var builder = MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(0L, 1L).anchorTime(LocalDate.of(2024, 7, 11)).numContextSamples(24)
              .option("data_coverage", COVERAGE);
          Request request = query.materialize(schema, builder.build());
          var payload = cast(Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8)));
          var context = PerValueEntitiesTest.rows(cast(cast(payload.get("context")).get("instance_table")));
          assertEquals(24, context.size());
          for (var row : context) {
            assertEquals(LATEST.truncatedTo(java.time.temporal.ChronoUnit.MICROS), Instant.parse(row.get("__kumo_anchor_time").toString()));
            long id = ((Number) row.get("__kumo_entity_ref_0")).longValue();
            assertEquals(zeroJune ? 0.0 : (id+1)*10.0, ((Number) row.get("TARGET")).doubleValue());
          }
          for (String side : List.of("context", "predict")) {
            var split = cast(payload.get(side));
            var instances = PerValueEntitiesTest.rows(cast(split.get("instance_table")));
            var cutoffs = new HashMap<Integer, Instant>();
            for (var row : instances) {
              Instant at = Instant.parse(row.get("__kumo_anchor_time").toString());
              cutoffs.put(((Number) row.get("instance_id")).intValue(), at);
              if (side.equals("predict")) assertEquals(Instant.parse("2024-07-11T00:00:00Z"), at);
            }
            var related = cast(split.get("related_tables"));
            for (var row : PerValueEntitiesTest.rows(cast(related.get("Sales"))))
              assertTrue(!Instant.parse(row.get("PurchasedAt").toString()).isAfter(cutoffs.get(((Number) row.get("instance_id")).intValue())));
          }
          final Schema checked = schema;
          var error = assertThrows(StructuredDataException.class, () ->
              query.materialize(checked, builder.contextAnchorTime(LocalDate.of(2024, 6, 1)).build()));
          assertTrue(error.getMessage().toLowerCase().contains("complete"), error.getMessage());
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }

  @org.junit.jupiter.api.Test
  void earlierCompleteWindowsSupplyEveryEntityDatePair() throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var sql = db.createStatement();
         var allocator = new RootAllocator()) {
      sql.execute("CREATE TABLE Customers AS SELECT i::BIGINT CustomerKey FROM range(20) t(i)");
      sql.execute("CREATE TABLE Sales AS SELECT (i*50+d)::BIGINT SaleKey, i::BIGINT CustomerKey, "
          + "TIMESTAMP '2024-03-01 12:00:00' - d * INTERVAL '1 day' PurchasedAt, "
          + "1::DOUBLE Amount FROM range(20) t(i), range(2,52) u(d)");
      try (var customers = Readers.readTable(db, "Customers", allocator);
           var sales = Readers.readTable(db, "Sales", allocator)) {
        var schema = Schema.fromData(Map.of("Customers", customers, "Sales", sales))
            .withPrimaryKey("Customers", "CustomerKey").withPrimaryKey("Sales", "SaleKey")
            .withTimeColumn("Sales", "PurchasedAt")
            .withRelationships(List.of(new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey")));
        var query = PredictiveQuery.parse("PREDICT MAX(Sales.Amount, 0, 1, days) FOR EACH Customers.CustomerKey");
        var latest = LocalDate.of(2024, 3, 1);
        var request = query.materialize(schema, MaterializeOptions.builder().indices(0L)
            .model(SdmClient.KUMO_RELATIONAL).anchorTime(latest.plusDays(2)).contextAnchorTime(latest)
            .numContextSamples(1000).option("max_pq_iterations", 1)
            .option("data_coverage", Map.of("Sales", List.of(List.of("2024-01-01", "2024-03-03")))).build());
        var draw = request.contextReport().parts().get(0);
        assertEquals(1000, draw.kept());
        assertEquals("full", draw.stopped());
        var payload = cast(Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8)));
        var rows = PerValueEntitiesTest.rows(cast(cast(payload.get("context")).get("instance_table")));
        record Pair(long customer, Instant anchor) {}
        var expected = new HashSet<Pair>();
        for (int customer = 0; customer < 20; customer++)
          for (int d = 2; d < 52; d++)
            expected.add(new Pair(customer, latest.minusDays(d).atStartOfDay().toInstant(ZoneOffset.UTC)));
        for (var row : rows) {
          assertEquals(1.0, ((Number) row.get("TARGET")).doubleValue());
          assertTrue(expected.remove(new Pair(((Number) row.get("__kumo_entity_ref_0")).longValue(),
              Instant.parse(row.get("__kumo_anchor_time").toString()))));
        }
        assertTrue(expected.isEmpty());
      }
    }
  }

  @SuppressWarnings("unchecked")
  static Map<String, Object> cast(Object value) { return (Map<String, Object>) value; }
}
