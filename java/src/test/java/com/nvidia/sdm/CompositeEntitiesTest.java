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

/**
 * A key of several columns repeated on the entity's table behaves as a key of one column does:
 * frames keep the first row and report the rows dropped; a database drops nothing, gives one label
 * for the key, and refuses to predict for it, since which row is meant would be a guess. The same
 * budgets as the Python test of the same name.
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
   * A database's repeated key is left in place: it gives one label, and scoring it is refused.
   * Other budgets are scored.
   *
   * <p>Assumptions: (S0, 0) is held twice with the same target; keys are not checked.
   */
  @Test void aRepeatedTupleKeyInADatabaseIsOneExampleAndNeverScored() throws Exception {
    try (Connection connection = budgets(0.0)) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("Budget", "StoreKey", "Month").checkKeys(false).build());
      assertEquals(targets(), CompositePathsTest.labels(schema, QUERY, LabelsOptions.builder(1000).build()));
      var refused = assertThrows(StructuredDataException.class, () -> materialize(schema, List.of("S0", 0L)));
      assertEquals("held_by_several_rows", refused.details().get("reason"), refused.getMessage());
      assertEquals(1, materialize(schema, List.of("S1", 1L)).predictRows());
    }
  }
}
