// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A group across tables whose path takes a hop of two columns: each return names the order line it
 * returns by {@code (order_id, line_no)}, the lines' key. The shop and hand counts of the core's
 * {@code group_composite_hop.rs}:
 *
 * <pre>
 * return  line    reason   refund  day
 * 100     (1, 2)  damaged  5       2023-12-12
 * 101     (2, 1)  late     7       2024-01-21
 * 102     (3, 1)  damaged  9       2024-02-10
 * 103     (1, 1)  late     11      2024-02-20
 * 104     (1, 2)  damaged  13      2024-03-06
 * 105     (2, 1)  late     15      2024-06-20
 * </pre>
 *
 * <p>Lines (1, 1) red, (1, 2) blue, (2, 1) red and (3, 1) blue; orders 1 and 3 on the web, 2 on the
 * app.
 */
class GroupCompositeHopTest {
  static final String REFUNDS = "PREDICT SUM(returns.refund, 0, 30, days) FOR EACH ";

  /** The colour of the line a return names, through the hop of two columns. */
  static final String COLOR = REFUNDS
      + "returns.(order_id, line_no) -> order_lines.(order_id, line_no) -> order_lines.color";

  /** The return's reason, and the channel of its line's order: the hop of two columns, then one of one. */
  static final String REASON_AND_CHANNEL = REFUNDS + "(returns.reason, returns.(order_id, line_no) -> "
      + "order_lines.(order_id, line_no) -> order_lines.order_id -> orders.order_id -> orders.channel)";

  /** Lines link to their orders; returns to their lines by the two columns of the lines' key. */
  static List<Relationship> links() {
    Map<String, String> line = new LinkedHashMap<>();
    line.put("order_id", "order_id");
    line.put("line_no", "line_no");
    return List.of(new Relationship("order_lines", "order_id", "orders", "order_id"),
        Relationship.of("returns", line, "order_lines"));
  }

  /** The shop above, in DuckDB. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE orders (order_id BIGINT, channel VARCHAR)");
      sql.execute("INSERT INTO orders VALUES (1, 'web'), (2, 'app'), (3, 'web')");
      sql.execute("CREATE TABLE order_lines (order_id BIGINT, line_no BIGINT, color VARCHAR)");
      sql.execute("INSERT INTO order_lines VALUES (1, 1, 'red'), (1, 2, 'blue'), (2, 1, 'red'), (3, 1, 'blue')");
      sql.execute("CREATE TABLE returns (return_id BIGINT, order_id BIGINT, line_no BIGINT, reason VARCHAR, "
          + "refund DOUBLE, returned_at TIMESTAMP)");
      sql.execute("INSERT INTO returns VALUES (100, 1, 2, 'damaged', 5.0, " + day.formatted(-80) + "), "
          + "(101, 2, 1, 'late', 7.0, " + day.formatted(-40) + "), (102, 3, 1, 'damaged', 9.0, " + day.formatted(-20)
          + "), (103, 1, 1, 'late', 11.0, " + day.formatted(-10) + "), (104, 1, 2, 'damaged', 13.0, "
          + day.formatted(5) + "), (105, 2, 1, 'late', 15.0, " + day.formatted(111) + ")");
    }
    return connection;
  }

  /** The shop's schema on {@code route}: keyed, linked, the returns dated by returned_at, nothing else dated. */
  static Schema described(String route, Connection connection) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("orders", "order_id").primaryKey("order_lines", "order_id", "line_no")
          .primaryKey("returns", "return_id").noTimeColumn("orders").noTimeColumn("order_lines")
          .timeColumn("returns", "returned_at").relationships(links()).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("orders", "order_lines", "returns"))
          tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("orders", "order_id")
            .withPrimaryKey("order_lines", "order_id", "line_no").withPrimaryKey("returns", "return_id")
            .withoutTimeColumn("orders").withoutTimeColumn("order_lines").withTimeColumn("returns", "returned_at")
            .withRelationships(links());
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /**
   * Groups through a hop of two columns are labelled by their own returns' refunds, in memory and on
   * DuckDB alike, where such a group failed before.
   *
   * <p>Assumptions: labelled at 2024-01-31, a group once its first return is before that date. By
   * hand: blue 9 (return 102) and red 11 (103); (damaged, web) 9 (102) and (late, app) 0; (late,
   * web) is not labelled, its first return being 2024-02-20.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void groupsThroughAHopOfTwoColumnsAreLabelledByTheirOwnRows(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection);
      assertEquals(Map.of("2024-01-31", Map.of("blue", 9.0, "red", 11.0)),
          GroupsAcrossTablesTest.labels(schema, COLOR, "2024-01-31"));
      assertEquals(Map.of("2024-01-31", Map.of("[damaged, web]", 9.0, "[late, app]", 0.0)),
          GroupsAcrossTablesTest.labels(schema, REASON_AND_CHANNEL, "2024-01-31"));
    }
  }
}
