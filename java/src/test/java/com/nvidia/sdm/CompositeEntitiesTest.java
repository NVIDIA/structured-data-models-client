// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A key of several columns repeated on the entity's table behaves as a key of one column does:
 * frames keep the first row and report the rows dropped; a database keeps one row of the key for
 * the whole run, the first it returns, says what it dropped where keys were checked, and predicts
 * for the key. The same budgets as the Python test of the same name.
 */
class CompositeEntitiesTest {
  static final String QUERY = "PREDICT Budget.Target FOR EACH Budget.(StoreKey, Month)";

  /** 600 budgets, store Si holding target i in months 0 and 1, then budget (S0, 0) again with {@code target}. */
  static Connection budgets(double target) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var sql = connection.createStatement()) {
      sql.execute("CREATE TABLE Budget AS SELECT 'S' || i StoreKey, m::BIGINT \"Month\", i::DOUBLE Target "
          + "FROM range(300) t(i) CROSS JOIN range(2) s(m) ORDER BY i, m");
      sql.execute("INSERT INTO Budget VALUES ('S0', 0, " + target + ")");
    }
    return connection;
  }

  /** Each budget's target, by hand: store Si holds i each month. */
  static Map<Object, Double> targets() {
    Map<Object, Double> labels = new HashMap<>();
    for (long i = 0; i < 300; i++) for (long m = 0; m < 2; m++) labels.put(List.of("S" + i, m), (double) i);
    return labels;
  }

  static Request materialize(Schema schema, List<Object> budget) {
    return PredictiveQuery.parse(QUERY).materialize(schema, MaterializeOptions.builder()
        .model(SdmClient.KUMO_RELATIONAL).indices(List.of(budget)).numContextSamples(8).build());
  }

  /**
   * Frames keep the first row of a repeated key and report the row dropped; that budget is scored
   * like any other.
   *
   * <p>Assumptions: (S0, 0) is held twice, first with target 0, last with 99.
   */
  @Test void aRepeatedTupleKeyInFramesKeepsItsFirstRowAndSaysSo() throws Exception {
    try (Connection connection = budgets(99.0); RootAllocator allocator = new RootAllocator();
        Table budget = Readers.readTable(connection, "Budget", allocator)) {
      Schema schema = Schema.fromData(Map.of("Budget", budget)).withPrimaryKey("Budget", "StoreKey", "Month");
      List<Map<Object, Double>> got = new ArrayList<>();
      var said = CompositeKeysTest.warnings(
          () -> got.add(CompositePathsTest.labels(schema, QUERY, LabelsOptions.builder(1000).build())));
      assertEquals(targets(), got.get(0));
      assertTrue(said.stream().anyMatch(line -> line.contains(
          "Budget: 1 of 601 rows dropped (1 with a repeated primary key)")), said::toString);
      assertEquals(1, materialize(schema, List.of("S0", 0L)).predictRows());
    }
  }

  /**
   * A database's repeated key is read as one of its rows: it gives one label, and predicting for it
   * answers, as for any other budget.
   *
   * <p>Assumptions: (S0, 0) is held twice with the same target; keys are not checked.
   */
  @Test void aRepeatedTupleKeyInADatabaseIsOneExampleAndIsScored() throws Exception {
    try (Connection connection = budgets(0.0)) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("Budget", "StoreKey", "Month").checkKeys(false).build());
      assertEquals(targets(), CompositePathsTest.labels(schema, QUERY, LabelsOptions.builder(1000).build()));
      assertEquals(1, materialize(schema, List.of("S0", 0L)).predictRows());
      assertEquals(1, materialize(schema, List.of("S1", 1L)).predictRows());
    }
  }

  /**
   * With keys checked, a source keeps the first row of a repeated key for the whole run and says
   * once what it dropped, counting every row, in the words frames use; predicting for that key
   * answers. A caller's own source is read by the fallback.
   *
   * <p>Assumptions: (S0, 0) is held twice, first with target 0, last with 99; the source returns the
   * rows in the order they were written.
   */
  @ParameterizedTest @ValueSource(strings = {"duckdb", "custom"})
  void aRepeatedTupleKeyOnASourceKeepsItsFirstRowAndSaysSo(String route) throws Exception {
    try (Connection connection = budgets(99.0); RootAllocator allocator = new RootAllocator();
        Table budget = Readers.readTable(connection, "Budget", allocator);
        GeneratedCasesTest.TablesSource custom = new GeneratedCasesTest.TablesSource(Map.of("Budget", budget))) {
      FromSourceOptions options = FromSourceOptions.builder().primaryKey("Budget", "StoreKey", "Month").build();
      Schema schema = route.equals("duckdb") ? Schema.fromSource(DuckDbSource.of(connection), options)
          : Schema.fromSource(custom, options);
      List<Request> made = new ArrayList<>();
      var said = CompositeKeysTest.warnings(() -> made.add(materialize(schema, List.of("S0", 0L))));
      assertEquals(1, made.get(0).predictRows());
      assertEquals(1, said.stream().filter(line -> line.contains("[FRAME_SCHEMA]") && line.contains(
          "[Budget: 1 of 601 rows dropped (1 with a repeated primary key)]")).count(), said::toString);
    }
  }
}
