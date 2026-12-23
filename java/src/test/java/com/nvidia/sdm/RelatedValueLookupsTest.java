// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import static com.nvidia.sdm.RelationalTest.map;

import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDate;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class RelatedValueLookupsTest {
  /** A region two links up from its customer, read along the path written. */
  static final String TARGET = "PREDICT Customers.ReferenceKey -> RegionRefs.ReferenceKey -> RegionRefs.RegionKey "
      + "-> Regions.RegionKey -> Regions.RegionName FOR EACH Customers.CustomerKey";
  /** Each customer's sales where its region, three links up from the sale, is north. */
  static final String FILTER = "PREDICT SUM(Sales.Amount WHERE Sales.CustomerKey -> Customers.CustomerKey "
      + "-> Customers.ReferenceKey -> RegionRefs.ReferenceKey -> RegionRefs.RegionKey -> Regions.RegionKey "
      + "-> Regions.RegionName = 'north', 0, 30, days) FOR EACH Customers.CustomerKey";
  static final List<String> NAMES = List.of("Customers", "RegionRefs", "Regions", "Sales");

  static void fixture(Connection db) throws Exception {
    try (var sql = db.createStatement()) {
      sql.execute("CREATE TABLE Customers AS SELECT i CustomerKey, CASE WHEN i=20 THEN NULL WHEN i=21 THEN 9999 ELSE i END ReferenceKey FROM range(24) t(i)");
      sql.execute("CREATE TABLE RegionRefs AS SELECT i ReferenceKey, CASE WHEN i=19 THEN NULL WHEN i=22 THEN 9999 ELSE i END RegionKey FROM range(240) t(i)");
      sql.execute("CREATE TABLE Regions AS SELECT i RegionKey, CASE WHEN i=23 THEN NULL WHEN i%2=0 THEN 'north' ELSE 'south' END RegionName FROM range(240) t(i)");
      sql.execute("CREATE TABLE Sales AS SELECT row_number() OVER () SaleKey, i CustomerKey, "
          + "TIMESTAMP '2024-03-01' + period * INTERVAL '1 day' PurchasedAt, (i+1)*amount Amount "
          + "FROM range(24) t(i) CROSS JOIN (VALUES (-60),(-30),(1),(10),(30),(60)) p(period) CROSS JOIN (VALUES (2),(3)) a(amount)");
    }
  }

  static Schema configure(Schema schema) {
    return schema.withPrimaryKey("Customers", "CustomerKey").withPrimaryKey("RegionRefs", "ReferenceKey")
        .withPrimaryKey("Regions", "RegionKey").withPrimaryKey("Sales", "SaleKey").withTimeColumn("Sales", "PurchasedAt")
        .withRelationships(List.of(new Relationship("Customers", "ReferenceKey", "RegionRefs", "ReferenceKey"),
            new Relationship("RegionRefs", "RegionKey", "Regions", "RegionKey"),
            new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey")));
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "custom", "partial", "duckdb"})
  void relatedLabelsKeepMissingMatchesAndHideAnswers(String route) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:"); var allocator = new RootAllocator()) {
      fixture(db);
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        if (!route.equals("duckdb")) for (String name : NAMES) tables.put(name, Readers.readTable(db, name, allocator));
        try (var source = route.equals("custom") || route.equals("partial")
            ? new GeneratedCasesTest.TablesSource(tables, route.equals("partial")) : null) {
          Schema schema = configure(route.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(db))
              : source == null ? Schema.fromData(tables) : Schema.fromSource(source));
          try (Table labels = PredictiveQuery.parse(TARGET).labels(schema, LabelsOptions.builder(100).build());
              var ids = labels.getVectorCopy(0); var targets = labels.getVectorCopy(2)) {
            assertEquals(19, labels.getRowCount());
            for (int row = 0; row < labels.getRowCount(); row++) {
              long id = ((Number) ids.getObject(row)).longValue();
              assertTrue(id < 19);
              assertEquals(id % 2 == 0 ? "north" : "south", targets.getObject(row).toString());
            }
          }
          try (Table labels = PredictiveQuery.parse(FILTER).labels(schema,
              LabelsOptions.builder(100).anchorTime(LocalDate.of(2024, 3, 1)).build());
              var ids = labels.getVectorCopy(0); var targets = labels.getVectorCopy(2)) {
            assertEquals(24, labels.getRowCount());
            for (int row = 0; row < labels.getRowCount(); row++) {
              long id = ((Number) ids.getObject(row)).longValue();
              assertEquals(id < 19 && id % 2 == 0 ? (id+1)*15.0 : 0.0, ((Number) targets.getObject(row)).doubleValue());
            }
          }
          Request request = PredictiveQuery.parse(TARGET).materialize(schema, MaterializeOptions.builder()
              .model(SdmClient.KUMO_RELATIONAL).indices(18L, 19L, 20L, 21L, 22L, 23L).numContextSamples(24).build());
          assertEquals(6, request.predictRows());
          var payload = RelationalTest.payload(request, 0);
          assertEquals(18, ((List<?>) RelationalTest.instance(payload, "context").get("rows")).size());
          for (String half : List.of("context", "predict")) {
            var regions = map(map(map(payload.get(half)).get("related_tables")).get("Regions"));
            assertFalse(((List<?>) regions.get("rows")).isEmpty());
            assertFalse(((List<?>) regions.get("columns")).contains("RegionName"));
          }
        }
      } finally { tables.values().forEach(Table::close); }
    }
  }

  @ParameterizedTest @ValueSource(strings = {"RegionRefs", "Regions"})
  void sourceMutationCannotChooseOneOfDuplicateParents(String parent) throws Exception {
    try (var db = DriverManager.getConnection("jdbc:duckdb:")) {
      fixture(db);
      Schema schema = configure(Schema.fromSource(DuckDbSource.of(db)));
      try (var sql = db.createStatement()) {
        sql.execute("INSERT INTO " + parent + " SELECT * FROM " + parent + " LIMIT 1");
      }
      var error = assertThrows(StructuredDataException.class,
          () -> PredictiveQuery.parse(TARGET).labels(schema, LabelsOptions.builder(100).build()));
      assertTrue(error.getMessage().contains(parent));
      assertTrue(error.getMessage().contains("more than one row"));
    }
  }
}
