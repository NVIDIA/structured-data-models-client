// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A sum over a table dated through its links counts a repeated key's first row only, and the run
 * says the row it dropped, on every route: in memory, on DuckDB, and on a source of the caller's own
 * that reads by scans or answers every read itself. The shop and hand counts of the core's {@code
 * repeated_keys.rs} ({@code LinesDated}): customers 0 and 2 {@code M}, 1 {@code F}; order 1 of
 * customer 0 on 2024-03-05, 2 of customer 1 on 2024-03-06, 3 of customer 2 on 2023-06-01; lines keyed
 * by order and line number, dated by their order: (1, 1) of 5.0, (2, 1) of 3.0, (3, 1) to (3, 100)
 * of 0.0, then a second row of (1, 1), of 500.0.
 */
class RepeatedKeyDatedThroughLinksTest {
  /** Each entity's spending on lines in the 30 days after an anchor, each line dated by its order. */
  static final String SPENT = "PREDICT SUM(orders.cid -> orders.oid -> lines.oid -> lines.amount, 0, 30, days "
      + "ON lines.oid -> orders.oid -> orders.at) FOR EACH ";

  /** What a run says of the line it drops. */
  static final String DROPPED = "[lines: 1 of 103 rows dropped (1 with a repeated primary key)]";

  static final List<Relationship> LINKS = List.of(new Relationship("orders", "cid", "customers", "cid"),
      new Relationship("lines", "oid", "orders", "oid"));

  static final List<String> TABLES = List.of("customers", "orders", "lines");

  /** The shop above, in DuckDB, line (1, 1)'s first row written first. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE customers AS SELECT * FROM (VALUES (0::BIGINT, 'M'), (1, 'F'), (2, 'M')) t(cid, gender)");
      sql.execute("CREATE TABLE orders AS SELECT oid, cid, placed AS \"at\" FROM (VALUES (1::BIGINT, 0::BIGINT, "
          + "TIMESTAMP '2024-03-05'), (2, 1, TIMESTAMP '2024-03-06'), (3, 2, TIMESTAMP '2023-06-01')) t(oid, cid, placed)");
      sql.execute("CREATE TABLE lines AS SELECT * FROM (VALUES (1::BIGINT, 1::BIGINT, 5.0::DOUBLE), (2, 1, 3.0)) "
          + "t(oid, line_no, amount)");
      sql.execute("INSERT INTO lines SELECT 3, i, 0.0 FROM range(1, 101) t(i)");
      sql.execute("INSERT INTO lines VALUES (1, 1, 500.0)");
    }
    return connection;
  }

  /** The shop's keys, dates and links on {@code source}, keys counted. */
  static Schema described(Source source) {
    return Schema.fromSource(source, FromSourceOptions.builder().primaryKey("customers", "cid")
        .primaryKey("orders", "oid").primaryKey("lines", "oid", "line_no").noTimeColumn("customers")
        .timeColumn("orders", "at").noTimeColumn("lines").relationships(LINKS).build());
  }

  /** The shop's tables read from {@code connection}; the caller closes them. */
  static Map<String, Table> tables(Connection connection, RootAllocator allocator) throws Exception {
    Map<String, Table> tables = new LinkedHashMap<>();
    for (String name : TABLES) tables.put(name, Readers.readTable(connection, name, allocator));
    return tables;
  }

  /**
   * The labels of {@code SPENT + entity} at 2024-03-01 on {@code route}, and how many times the run
   * said {@link #DROPPED}.
   */
  static Map.Entry<Map<Object, Double>, Long> labelled(String route, String entity) throws Exception {
    LabelsOptions at = LabelsOptions.builder(100).anchorTime(LocalDateTime.of(2024, 3, 1, 0, 0)).build();
    try (Connection connection = shop(); RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> read = tables(connection, allocator);
      Source custom = null;
      try {
        custom = switch (route) {
          case "scans" -> new GeneratedCasesTest.TablesSource(read);
          case "pushed" -> new GroupingSourceTest.FullSource(read, false, true);
          default -> null;
        };
      } finally {
        read.values().forEach(Table::close);
      }
      Source source = custom;
      try {
        List<Map<Object, Double>> got = new ArrayList<>();
        var said = CompositeKeysTest.warnings(() -> {
          Schema schema = switch (route) {
            case "frames" -> inMemory(connection);
            case "duckdb" -> described(DuckDbSource.of(connection));
            default -> described(source);
          };
          return got.add(CompositePathsTest.labels(schema, SPENT + entity, at));
        });
        return Map.entry(got.get(0), said.stream()
            .filter(line -> line.contains("[FRAME_SCHEMA]") && line.contains(DROPPED)).count());
      } finally {
        if (source instanceof AutoCloseable closing) closing.close();
      }
    }
  }

  /** The shop's tables in memory, keyed, dated and linked as {@link #described} declares them. */
  static Schema inMemory(Connection connection) throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> read = tables(connection, allocator);
      try {
        return Schema.fromData(read).withPrimaryKey("customers", "cid").withPrimaryKey("orders", "oid")
            .withPrimaryKey("lines", "oid", "line_no").withoutTimeColumn("customers")
            .withTimeColumn("orders", "at").withoutTimeColumn("lines").withRelationships(LINKS);
      } finally {
        read.values().forEach(Table::close);
      }
    }
  }

  /**
   * A sum over a table dated through links, whose key repeats with its repeats counted, counts each
   * key's first row only and says the row it drops once, on every route.
   *
   * <p>Assumptions: by hand, the lines whose order is placed in the 30 days after 2024-03-01 are
   * (1, 1) of customer 0 and (2, 1) of customer 1; customer 2's order is earlier. So 5.0, 3.0 and
   * 0.0; counting (1, 1)'s second row too would make customer 0 505.0.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "scans", "pushed"})
  void aSumOverATableDatedThroughLinksCountsARepeatedKeysFirstRowOnly(String route) throws Exception {
    var labelled = labelled(route, "customers.cid");
    assertEquals(Map.of(0L, 5.0, 1L, 3.0, 2L, 0.0), labelled.getKey());
    assertEquals(1L, labelled.getValue());
  }

  /**
   * The same for each gender: {@code M} holds customers 0 and 2, {@code F} customer 1.
   *
   * <p>Assumptions: by hand, {@code M} 5.0 + 0.0 and {@code F} 3.0; counting (1, 1)'s second row too
   * would make {@code M} 505.0.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb", "scans", "pushed"})
  void aGroupsSumOverATableDatedThroughLinksCountsARepeatedKeysFirstRowOnly(String route) throws Exception {
    var labelled = labelled(route, "customers.gender");
    assertEquals(Map.of("F", 3.0, "M", 5.0), labelled.getKey());
    assertEquals(1L, labelled.getValue());
  }
}
