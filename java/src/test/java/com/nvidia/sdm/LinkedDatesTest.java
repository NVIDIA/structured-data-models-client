// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDate;
import java.util.*;
import java.util.stream.Stream;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * A sale's date read through its links with {@code ON}, one or two hops away, gives the labels
 * and the historical model inputs Python gives, and resolves current parent keys.
 */
class LinkedDatesTest {
  static final LocalDate ANCHOR = LocalDate.of(2024, 3, 1);

  /** Each customer's sales, counted by the date of the sale's order, {@code hops} links away. */
  static String query(int hops) {
    String date = hops == 1 ? "Sales.OrderDateKey -> Dates.DateKey -> Dates.Date"
        : "Sales.OrderDateKey -> DateReferences.ReferenceKey -> DateReferences.DateKey -> Dates.DateKey -> Dates.Date";
    return "PREDICT SUM(Sales.Amount, 0, 30, days ON " + date + ") FOR EACH Customers.CustomerKey";
  }

  static void fixture(Connection db) throws Exception {
    try (var sql = db.createStatement()) {
      sql.execute("CREATE TABLE Customers AS SELECT i CustomerKey FROM range(24) t(i)");
      sql.execute("CREATE TABLE Dates AS SELECT i DateKey, TIMESTAMP '2024-03-01' + (i-120) * INTERVAL '1 day' Date FROM range(240) t(i)");
      sql.execute("CREATE TABLE DateReferences AS SELECT DateKey ReferenceKey, DateKey FROM Dates");
      sql.execute("CREATE TABLE Sales AS SELECT row_number() OVER () SaleKey, i CustomerKey, "
          + "120 + period + offset_day OrderDateKey, (i+1) * amount Amount FROM range(24) t(i) "
          + "CROSS JOIN (VALUES (-90),(-60),(-30),(0),(30),(60)) p(period) "
          + "CROSS JOIN (VALUES (1,2.0),(10,3.0),(10,3.0),(30,5.0)) a(offset_day,amount)");
    }
  }

  static Schema configure(Schema schema, int hops) {
    schema = schema.withPrimaryKey("Customers", "CustomerKey").withPrimaryKey("Sales", "SaleKey")
        .withPrimaryKey("Dates", "DateKey").withPrimaryKey("DateReferences", "ReferenceKey");
    var links = new ArrayList<>(List.of(new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey")));
    if (hops == 1) links.add(new Relationship("Sales", "OrderDateKey", "Dates", "DateKey"));
    else {
      links.add(new Relationship("Sales", "OrderDateKey", "DateReferences", "ReferenceKey"));
      links.add(new Relationship("DateReferences", "DateKey", "Dates", "DateKey"));
    }
    return schema.withRelationships(links);
  }

  static Stream<Arguments> sources() {
    return Stream.of("frames", "custom", "partial", "duckdb").flatMap(source -> Stream.of(1, 2).map(hops -> Arguments.of(source, hops)));
  }

  static Schema sourceSchema(Source source) {
    return Schema.fromSource(source, FromSourceOptions.builder().primaryKey("Customers", "CustomerKey")
        .primaryKey("Sales", "SaleKey").primaryKey("Dates", "DateKey")
        .primaryKey("DateReferences", "ReferenceKey").build());
  }

  @ParameterizedTest @MethodSource("sources")
  void linkedDatesGiveIndependentLabelsAndHistoricalModelInputs(String source, int hops) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var allocator = new RootAllocator()) {
      fixture(db);
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        if (!source.equals("duckdb")) for (String name : List.of("Customers", "Sales", "Dates", "DateReferences"))
          tables.put(name, Readers.readTable(db, name, allocator));
        try (var custom = (source.equals("custom") || source.equals("partial")) ? new GeneratedCasesTest.TablesSource(tables, source.equals("partial")) : null) {
          Schema schema = configure(source.equals("duckdb") ? sourceSchema(DuckDbSource.of(db))
              : custom != null ? sourceSchema(custom) : Schema.fromData(tables), hops);
          try (Table labels = PredictiveQuery.parse(query(hops)).labels(schema, LabelsOptions.builder(24).anchorTime(ANCHOR).build());
              FieldVector ids = labels.getVectorCopy(0); FieldVector targets = labels.getVectorCopy(2)) {
            assertEquals(24, labels.getRowCount());
            for (int row = 0; row < labels.getRowCount(); row++)
              assertEquals((((Number) ids.getObject(row)).longValue() + 1) * 13.0, ((Number) targets.getObject(row)).doubleValue());
          }
          var request = PredictiveQuery.parse(query(hops)).materialize(schema, MaterializeOptions.builder()
              .model(SdmClient.KUMO_RELATIONAL).indices(0L, 1L).anchorTime(ANCHOR.plusDays(60))
              .contextAnchorTime(ANCHOR).numContextSamples(24).build());
          assertEquals(2, request.predictRows());
          var said = new PerValueEntitiesTest.Said(
              cast(com.nvidia.sdm.internal.Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8))), List.of(),
              request.payloads().size());
          for (String part : List.of("context", "predict")) {
            var instances = PerValueEntitiesTest.instances(said, part);
            var split = cast(said.payload().get(part));
            var related = cast(split.get("related_tables"));
            var sales = PerValueEntitiesTest.rows(cast(related.get("Sales")));
            assertFalse(sales.isEmpty());
            for (var sale : sales) {
              int instance = ((Number) sale.get("instance_id")).intValue();
              String time = sale.keySet().stream().filter(k -> k.startsWith("__kumo_time_")).findFirst().orElseThrow();
              assertTrue(java.time.Instant.parse(sale.get(time).toString()).compareTo(
                  java.time.Instant.parse(instances.stream().filter(row -> ((Number) row.get("instance_id")).intValue() == instance)
                      .findFirst().orElseThrow().get("__kumo_anchor_time").toString())) <= 0);
            }
          }
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }

  @SuppressWarnings("unchecked") static Map<String, Object> cast(Object value) { return (Map<String, Object>) value; }

  @Test void sourceChangesCannotChooseAParentAndMissingDatesAreCounted() throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:")) {
      fixture(db);
      Schema schema = configure(sourceSchema(DuckDbSource.of(db)), 2);
      var query = PredictiveQuery.parse(query(2));
      var options = LabelsOptions.builder(24).anchorTime(ANCHOR).build();
      try (var sql = db.createStatement()) {
        sql.execute("INSERT INTO Dates SELECT * FROM Dates WHERE DateKey=31");
        var error = assertThrows(StructuredDataException.class, () -> query.labels(schema, options));
        assertTrue(error.getMessage().contains("unique parent key 'Dates.DateKey'"));
        sql.execute("DELETE FROM Dates WHERE DateKey=31");
        PrintStream old = System.err;
        var output = new ByteArrayOutputStream();
        try {
          System.setErr(new PrintStream(output, true, StandardCharsets.UTF_8));
          try (Table ignored = query.labels(schema, options)) { assertEquals(24, ignored.getRowCount()); }
        } finally { System.setErr(old); }
        String warning = output.toString(StandardCharsets.UTF_8);
        assertTrue(warning.contains("24 of 576 source row(s)"), warning);
        assertTrue(warning.contains("Sales.OrderDateKey -> DateReferences.ReferenceKey -> DateReferences.DateKey "
            + "-> Dates.DateKey -> Dates.Date"), warning);
      }
    }
  }
}
