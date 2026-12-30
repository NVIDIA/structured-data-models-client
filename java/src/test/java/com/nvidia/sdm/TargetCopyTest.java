// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A column sent with the examples that equals the answer on every labelled example, with two labels
 * or more, is said to be a possible copy of the answer ({@code TARGET_COPY}), and is still sent. The
 * shop of the core's {@code target_copy.rs}: product {@code i} of 0 to 29, priced {@code 10 + i},
 * {@code PriceCopy} the same price as a whole number, {@code Almost} the same but for product 0's,
 * 999.
 */
class TargetCopyTest {
  /** The products above, in DuckDB. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE Products AS SELECT i::BIGINT AS ProductKey, (10 + i)::DOUBLE AS Price, "
          + "(10 + i)::BIGINT AS PriceCopy, CASE WHEN i = 0 THEN 999 ELSE 10 + i END::BIGINT AS Almost "
          + "FROM range(0, 30) t(i)");
    }
    return connection;
  }

  /** The shop's schema on {@code route}: keyed by ProductKey, undated. */
  static Schema described(String route, Connection connection) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("Products", "ProductKey").noTimeColumn("Products").build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        tables.put("Products", Readers.readTable(connection, "Products", allocator));
        return Schema.fromData(tables).withPrimaryKey("Products", "ProductKey").withoutTimeColumn("Products");
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** The {@code TARGET_COPY} warnings {@code query} gives, products 23 to 25 asked. */
  static List<String> copies(String query, Schema schema) throws Exception {
    List<Request> made = new ArrayList<>();
    var said = AmbiguousLinksTest.warningsOf("TARGET_COPY", () -> made.add(PredictiveQuery.parse(query)
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(List.of(23L, 24L, 25L)).build())));
    return said.stream().map(line -> line.substring(line.indexOf("[TARGET_COPY]"))).toList();
  }

  /**
   * A whole-number column equal to the price on every labelled example sent is said, compared as
   * numbers; the near copy is not.
   *
   * <p>Assumptions: products 23 to 25 scored, so the other 27 are the labelled examples sent;
   * {@code PriceCopy} equals each price, {@code Almost} differs on product 0 (999 for 10).
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aColumnEqualToTheAnswerOnEveryExampleIsSaid(String route) throws Exception {
    try (Connection connection = shop()) {
      assertEquals(List.of("[TARGET_COPY] Products.PriceCopy equals the answer on all 27 labelled examples sent, so it "
          + "may be a copy of the answer. The model is still shown this column."),
          copies("PREDICT Products.Price FOR EACH Products.ProductKey", described(route, connection)));
    }
  }

  /**
   * A near copy of the answer is not said: asked for {@code Almost}, the price and its whole-number
   * copy each equal the answer on all labelled examples but product 0.
   *
   * <p>Assumptions: products 23 to 25 scored, so the other 27, product 0 among them, are the
   * labelled examples sent.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aNearCopyOfTheAnswerIsNotSaid(String route) throws Exception {
    try (Connection connection = shop()) {
      assertEquals(List.of(), copies("PREDICT Products.Almost FOR EACH Products.ProductKey",
          described(route, connection)));
    }
  }
}
