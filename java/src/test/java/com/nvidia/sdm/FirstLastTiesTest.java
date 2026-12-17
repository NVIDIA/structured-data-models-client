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
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Of rows at the same time, {@code FIRST} takes the least value and {@code LAST} the greatest, so
 * the answer does not depend on the order a source returns rows in. Numbers compare by value, text
 * by character code. The same sales as the Python test of the tie rule.
 */
class FirstLastTiesTest {
  /**
   * Sales after the anchor, each (customer, amount, channel, day); a null is an empty value. Customer
   * 0 has two values at day 1 and two at day 30, and one larger than all of them between; customer 1
   * has no value, customer 2 buys after the window and customer 3 has one value.
   */
  static final List<Object[]> SALES = List.of(
      new Object[] {0, 10.0, "banana", 1}, new Object[] {0, 9.5, "Cherry", 1},
      new Object[] {0, 100.0, "zzz", 10}, new Object[] {0, -1.0, "apple", 30},
      new Object[] {0, 2.0, "Banana", 30}, new Object[] {1, null, null, 1},
      new Object[] {1, null, null, 30}, new Object[] {2, 5.0, "web", 60},
      new Object[] {3, null, null, 1}, new Object[] {3, 7.0, "web", 10},
      new Object[] {3, null, null, 30});
  /** The sales in each order the rows are written in. */
  static final Map<String, List<Integer>> ORDERS = Map.of(
      "given", List.of(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
      "reversed", List.of(10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
      "shuffled", List.of(4, 9, 1, 6, 0, 10, 3, 7, 2, 8, 5));

  /**
   * Four customers in a new DuckDB, each with a sale ten days before the anchor, which no window
   * holds, then the sales in {@code order}.
   */
  static Connection shop(String order) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var sql = connection.createStatement()) {
      sql.execute("CREATE TABLE Customers AS SELECT i::BIGINT CustomerKey FROM range(4) t(i)");
      sql.execute("CREATE TABLE Sales AS SELECT (100 + i)::BIGINT SaleKey, i::BIGINT CustomerKey, 1.0::DOUBLE Amount, "
          + "'web' Channel, TIMESTAMP '2024-03-01' - INTERVAL '10 days' PurchasedAt FROM range(4) t(i)");
      StringJoiner rows = new StringJoiner(", ");
      for (int at : ORDERS.get(order)) {
        Object[] sale = SALES.get(at);
        rows.add("(" + at + ", " + sale[0] + ", " + sale[1] + ", " + (sale[2] == null ? "NULL" : "'" + sale[2] + "'")
            + ", TIMESTAMP '2024-03-01' + " + sale[3] + " * INTERVAL '1 day')");
      }
      sql.execute("INSERT INTO Sales VALUES " + rows);
    }
    return connection;
  }

  /** The shop's schema on {@code route}, the channel read as a category. */
  static Schema described(String route, Connection connection) throws Exception {
    Schema schema;
    if (route.equals("duckdb")) {
      schema = Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("Customers", "CustomerKey").primaryKey("Sales", "SaleKey")
          .timeColumn("Sales", "PurchasedAt").build());
    } else {
      try (RootAllocator allocator = new RootAllocator()) {
        Map<String, Table> tables = new LinkedHashMap<>();
        try {
          for (String name : List.of("Customers", "Sales")) tables.put(name, Readers.readTable(connection, name, allocator));
          schema = Schema.fromData(tables).withPrimaryKey("Customers", "CustomerKey")
              .withPrimaryKey("Sales", "SaleKey").withTimeColumn("Sales", "PurchasedAt");
        } finally {
          tables.values().forEach(Table::close);
        }
      }
    }
    return schema.withRelationships(List.of(new Relationship("Sales", "CustomerKey", "Customers", "CustomerKey")))
        .withStype("Sales", "Channel", "categorical");
  }

  /**
   * Each customer's {@code aggregation} of {@code column} over the 30 days after the anchor: a
   * number as a double, a category as its text.
   */
  static Map<Long, Object> tied(String aggregation, String column, String route, String order) throws Exception {
    try (Connection connection = shop(order)) {
      Map<Long, Object> labels = new TreeMap<>();
      PartialSourceJourneyTest.labels(described(route, connection), "PREDICT " + aggregation + "(Sales."
          + column + ", 0, 30, days) FOR EACH Customers.CustomerKey")
          .forEach((customer, label) -> labels.put(customer,
              label instanceof Number number ? number.doubleValue() : CompositePathsTest.id(label)));
      return labels;
    }
  }

  /**
   * Of numbers at the same time, {@code FIRST} takes the least and {@code LAST} the greatest, by
   * value, whatever order the rows come in: customer 0's first is 9.5 (of 10.0 and 9.5 at day 1)
   * and its last 2.0 (of -1.0 and 2.0 at day 30); customer 3's both are 7.0.
   *
   * <p>Assumptions: a customer with no value in the window has no label.
   */
  @ParameterizedTest
  @CsvSource({"frames, given", "frames, reversed", "frames, shuffled", "duckdb, given", "duckdb, reversed",
      "duckdb, shuffled"})
  void numberTiesPickTheLeastFirstAndTheGreatestLast(String route, String order) throws Exception {
    assertEquals(Map.of(0L, 9.5, 3L, 7.0), tied("FIRST", "Amount", route, order));
    assertEquals(Map.of(0L, 2.0, 3L, 7.0), tied("LAST", "Amount", route, order));
  }

  /**
   * Of categories at the same time, {@code FIRST} takes the least and {@code LAST} the greatest by
   * character code, every capital letter before every small one, whatever order the rows come in:
   * customer 0's first is 'Cherry' (of 'banana' and 'Cherry' at day 1) and its last 'apple' (of
   * 'apple' and 'Banana' at day 30); customer 3's both are 'web'.
   *
   * <p>Assumptions: the channel is read as a category.
   */
  @ParameterizedTest
  @CsvSource({"frames, given", "frames, reversed", "frames, shuffled", "duckdb, given", "duckdb, reversed",
      "duckdb, shuffled"})
  void categoryTiesPickByCharacterCode(String route, String order) throws Exception {
    assertEquals(Map.of(0L, "Cherry", 3L, "web"), tied("FIRST", "Channel", route, order));
    assertEquals(Map.of(0L, "apple", 3L, "web"), tied("LAST", "Channel", route, order));
  }
}
