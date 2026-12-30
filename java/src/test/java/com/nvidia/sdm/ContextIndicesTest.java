// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.jdbc.ArrowColumns;
import java.sql.DriverManager;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class ContextIndicesTest {
  static Table customers(RootAllocator allocator) {
    var schema = new org.apache.arrow.vector.types.pojo.Schema(List.of(
        ArrowColumns.field("CustomerKey", ArrowColumns.INT64, null),
        ArrowColumns.field("Segment", ArrowColumns.UTF8, null),
        ArrowColumns.field("Age", ArrowColumns.INT64, null)));
    List<Object> ids = new ArrayList<>(), segments = new ArrayList<>(), ages = new ArrayList<>();
    for (int i = 1; i <= 12; i++) {
      ids.add((long) i);
      segments.add(i >= 11 ? null : i % 2 == 0 ? "Gold" : "Silver");
      ages.add((long) (20 + i));
    }
    try (var root = ArrowColumns.batch(schema, List.of(ids, segments, ages), allocator)) {
      return new Table(root.getFieldVectors());
    }
  }

  static Map<Long, String> contextLabels(Request request) throws Exception {
    Map<Long, String> found = new HashMap<>();
    try (var allocator = new RootAllocator(); var reader = request.context().read(allocator)) {
      while (reader.loadNextBatch()) {
        var root = reader.getVectorSchemaRoot();
        var keys = root.getVector(request.isRelational() ? "__kumo_entity_ref_0" : "CustomerKey");
        var labels = root.getVector(request.isRelational() ? "TARGET" : "Segment");
        for (int i = 0; i < root.getRowCount(); i++)
          found.put(((Number) keys.getObject(i)).longValue(), labels.getObject(i).toString());
      }
    }
    return found;
  }

  @ParameterizedTest @ValueSource(strings = {"frames", "custom", "partial", "duckdb"})
  void selectedContextExcludesScoredAndUnlabelledCustomers(String source) throws Exception {
    try (var allocator = new RootAllocator(); var table = customers(allocator);
        var custom = (source.equals("custom") || source.equals("partial")) ? new GeneratedCasesTest.TablesSource(Map.of("Customers", table), source.equals("partial")) : null;
        var sql = source.equals("duckdb") ? DriverManager.getConnection("jdbc:duckdb:") : null;
        var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      Schema schema;
      if (sql != null) {
        try (var statement = sql.createStatement()) {
          statement.execute("CREATE TABLE Customers (CustomerKey BIGINT, Segment VARCHAR, Age BIGINT)");
          for (int i = 1; i <= 12; i++) statement.execute(
              "INSERT INTO Customers VALUES (" + i + ", "
              + (i >= 11 ? "NULL" : i % 2 == 0 ? "'Gold'" : "'Silver'") + ", " + (20 + i) + ")");
        }
        schema = Schema.fromSource(DuckDbSource.of(sql));
      } else {
        schema = source.equals("frames") ? Schema.fromData(Map.of("Customers", table)) : Schema.fromSource(custom);
      }
      schema = schema.withPrimaryKey("Customers", "CustomerKey").withStype("Customers", "Segment", "categorical");
      Request request = PredictiveQuery.parse("PREDICT Customers.Segment FOR EACH Customers.CustomerKey")
          .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(4L, 1L, 12L).contextIndices(List.of(2L, 3L, 4L, 11L)).numContextSamples(20).rowsPerCall(2).build());
      assertEquals(4, request.contextRows());
      assertEquals(Map.of(2L, "Gold", 3L, "Silver"), contextLabels(request));
      assertEquals(3, request.predictRows());
      var result = client.predict(request, SdmClient.KUMO_RELATIONAL);
      assertEquals(Map.of(0L, 4L, 1L, 1L, 2L, 12L), result.items().stream().collect(
          java.util.stream.Collectors.toMap(PredictionItem::rowIndex, PredictionItem::id)));
    }
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void suppliedRowsHonorSelectedContext(boolean explicitModel) throws Exception {
    try (var allocator = new RootAllocator(); var table = customers(allocator);
        var root = ArrowColumns.batch(new org.apache.arrow.vector.types.pojo.Schema(List.of(
            ArrowColumns.field("CustomerKey", ArrowColumns.INT64, null),
            ArrowColumns.field("Age", ArrowColumns.INT64, null))),
            List.of(List.of(20L), List.of(40L)), allocator);
        var predict = new Table(root.getFieldVectors())) {
      var schema = Schema.fromData(Map.of("Customers", table))
          .withPrimaryKey("Customers", "CustomerKey")
          .withStype("Customers", "Segment", "categorical");
      var builder = MaterializeOptions.builder().contextIndices(2L, 3L, 11L);
      if (explicitModel) builder.model(SdmClient.KUMO_TABULAR);
      var request = PredictiveQuery.parse("PREDICT Customers.Segment FOR EACH Customers.CustomerKey")
          .materialize(schema, predict, builder.build());
      assertEquals(Map.of(2L, "Gold", 3L, "Silver"), contextLabels(request));
      assertEquals(1, request.predictRows());
      assertFalse(request.isRelational());
      assertThrows(StructuredDataException.class, () ->
          PredictiveQuery.parse("PREDICT Customers.Segment FOR EACH Customers.CustomerKey")
              .materialize(schema, predict, MaterializeOptions.builder().contextIndices(11L, 12L).build()));
    }
  }

  @ParameterizedTest @ValueSource(booleans = {false, true})
  void singleTableSelectionKeepsTabularDispatch(boolean explicitModel) throws Exception {
    try (var allocator = new RootAllocator(); var table = customers(allocator)) {
      var schema = Schema.fromData(Map.of("Customers", table))
          .withPrimaryKey("Customers", "CustomerKey")
          .withStype("Customers", "Segment", "categorical");
      var builder = MaterializeOptions.builder().indices(4L, 1L, 12L)
          .contextIndices(2L, 3L, 4L, 11L);
      if (explicitModel) builder.model(SdmClient.KUMO_TABULAR);
      var request = PredictiveQuery.parse("PREDICT Customers.Segment FOR EACH Customers.CustomerKey")
          .materialize(schema, builder.build());
      assertFalse(request.isRelational());
      assertEquals(2, request.contextRows());
      assertEquals(Map.of(2L, "Gold", 3L, "Silver"), contextLabels(request));
      assertEquals(3, request.predictRows());
      var error = assertThrows(StructuredDataException.class, () ->
          PredictiveQuery.parse("PREDICT Customers.Segment FOR EACH Customers.CustomerKey")
              .materialize(schema, MaterializeOptions.builder().indices(4L, 1L, 12L)
                  .contextIndices(4L, 11L, 12L).build()));
      assertTrue(error.getMessage().contains("context"));
    }
  }

}
