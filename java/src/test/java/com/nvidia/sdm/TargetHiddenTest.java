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
 * Predicting a column that holds a link hides the link from the model: the model is not shown the
 * predicted column, so it cannot follow the link that column holds either. The run says so once, as
 * {@code TARGET_HIDDEN}, in the core's words, like any other warning. The same cases as the Python
 * test {@code test_target_hidden.py}.
 */
class TargetHiddenTest {
  static final String CATEGORY = "PREDICT Products.CategoryKey FOR EACH Products.ProductKey";
  static final String PRICE = "PREDICT Products.Price FOR EACH Products.ProductKey";
  /** The core's words for {@code CATEGORY}. */
  static final String SAID = "[TARGET_HIDDEN] You are predicting Products.CategoryKey. The model is not "
      + "shown that column, because it holds the answer. For the same reason it cannot follow the link from "
      + "Products to Categories, so these predictions do not use data from Categories through that link.";
  static final Relationship LINK = new Relationship("Products", "CategoryKey", "Categories", "CategoryKey");

  /** 30 products, product i in category i % 3 + 1, priced 10 + i, and the three categories, in DuckDB. */
  static Connection catalog() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE Products AS SELECT i::BIGINT ProductKey, (i % 3 + 1)::BIGINT CategoryKey, "
          + "(10.0 + i)::DOUBLE Price FROM range(30) t(i)");
      sql.execute("CREATE TABLE Categories AS SELECT CategoryKey::BIGINT CategoryKey, Name "
          + "FROM (VALUES (1, 'a'), (2, 'b'), (3, 'c')) t(CategoryKey, Name)");
    }
    return connection;
  }

  /** The catalog's schema on {@code route}, keyed, products linked to categories. */
  static Schema described(String route, Connection connection) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("Products", "ProductKey").primaryKey("Categories", "CategoryKey")
          .relationships(List.of(LINK)).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("Products", "Categories"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("Products", "ProductKey")
            .withPrimaryKey("Categories", "CategoryKey").withRelationships(List.of(LINK));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** The {@code TARGET_HIDDEN} warnings a run gave, and how many model calls it made. */
  record Said(List<String> warnings, int calls) {}

  /** What materializing {@code query} for three products, one model call each, said. */
  static Said said(String query, Schema schema) throws Exception {
    List<Request> made = new ArrayList<>();
    List<String> lines = AmbiguousLinksTest.warningsOf("TARGET_HIDDEN", () -> made.add(PredictiveQuery.parse(query)
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(List.of(23L, 24L, 25L)).rowsPerCall(1).build())));
    return new Said(lines.stream().map(line -> line.substring(line.indexOf("[TARGET_HIDDEN]"))).toList(),
        made.get(0).payloads().size());
  }

  /**
   * The predicted column holds the link to {@code Categories}: the run says so once, in the core's
   * words, though it makes three model calls.
   *
   * <p>Assumptions: {@code rowsPerCall(1)} splits the three products into three calls.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void predictingAColumnThatHoldsALinkSaysSoOnce(String route) throws Exception {
    try (Connection connection = catalog()) {
      assertEquals(new Said(List.of(SAID), 3), said(CATEGORY, described(route, connection)));
    }
  }

  /**
   * {@code Products.Price} holds no link, so nothing is said of one.
   *
   * <p>Assumptions: the same catalog and products as above.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void predictingAColumnWithNoLinkSaysNothingOfIt(String route) throws Exception {
    try (Connection connection = catalog()) {
      assertEquals(List.of(), said(PRICE, described(route, connection)).warnings());
    }
  }
}
