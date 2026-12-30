// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A table with several time columns, declared as a list. The first says when a row is known; each
 * later one, such as a ship date, is blanked in the model input while it is after the example's
 * anchor. {@code ON} after a window names the date it counts by. The same cases as the Python test
 * {@code test_several_time_columns.py}, in memory and on DuckDB.
 *
 * <p>Five sales of three customers, by when each was sold and shipped:
 *
 * <pre>
 * sale  customer  sold_at     shipped_at
 * 1     1         2024-01-05  2024-01-10
 * 2     1         2024-01-20  2024-02-05
 * 3     2         2023-12-28  2024-01-03
 * 4     2         2024-01-25  never
 * 5     3         2024-02-10  2024-02-12
 * </pre>
 */
@SuppressWarnings("unchecked")
class SeveralTimeColumnsTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 1, 1, 0, 0);
  static final Relationship LINK = new Relationship("sales", "customer_id", "customers", "customer_id");

  /** The shop above, in DuckDB. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE customers AS SELECT i::BIGINT customer_id FROM range(1, 4) t(i)");
      sql.execute("CREATE TABLE sales AS SELECT sale_id::BIGINT sale_id, customer_id::BIGINT customer_id, "
          + "amount::DOUBLE amount, sold_at::TIMESTAMP sold_at, shipped_at::TIMESTAMP shipped_at FROM (VALUES "
          + "(1, 1, 10.0, '2024-01-05', '2024-01-10'), (2, 1, 20.0, '2024-01-20', '2024-02-05'), "
          + "(3, 2, 30.0, '2023-12-28', '2024-01-03'), (4, 2, 40.0, '2024-01-25', NULL), "
          + "(5, 3, 50.0, '2024-02-10', '2024-02-12')) t(sale_id, customer_id, amount, sold_at, shipped_at)");
    }
    return connection;
  }

  /** The shop's schema on {@code route}, keyed and linked, the sales timed by sold_at then shipped_at. */
  static Schema described(String route, Connection connection) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("customers", "customer_id").primaryKey("sales", "sale_id")
          .timeColumns("sales", "sold_at", "shipped_at").relationships(List.of(LINK)).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("customers", "sales")) tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("customers", "customer_id").withPrimaryKey("sales", "sale_id")
            .withTimeColumns("sales", "sold_at", "shipped_at").withRelationships(List.of(LINK));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** Each customer's sales in the 30 days after {@code ANCHOR}, counted by {@code date}. */
  static Map<Long, Double> counted(Schema schema, String date) throws Exception {
    String query = "PREDICT COUNT(sales.*, 0, 30, days ON " + date + ") FOR EACH customers.customer_id";
    Map<Long, Double> counts = new TreeMap<>();
    try (Table labels = PredictiveQuery.parse(query).labels(schema, LabelsOptions.builder(10).anchorTime(ANCHOR).build());
        FieldVector entities = labels.getVectorCopy("ENTITY");
        FieldVector targets = labels.getVectorCopy("TARGET")) {
      for (int row = 0; row < labels.getRowCount(); row++)
        counts.put(((Number) entities.getObject(row)).longValue(), ((Number) targets.getObject(row)).doubleValue());
    }
    return counts;
  }

  /**
   * The later time column holds through description, an edit and, in memory, a snapshot read back,
   * and is still sent: the ship date counts.
   *
   * <p>Assumptions: by ship date, January holds sale 1 of customer 1 and sale 3 of customer 2,
   * {1: 1, 2: 1, 3: 0}. A schema over a source holds a connection, so only the one in memory is
   * saved.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aListOfTimeColumnsRoundTripsWithItsLaterColumns(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection);
      assertEquals("sold_at", schema.table("sales").timeColumn().orElseThrow());
      assertEquals(List.of("shipped_at"), schema.table("sales").laterTimeColumns());
      List<Schema> kept = new ArrayList<>(List.of(schema, schema.withStype("sales", "amount", "numerical")));
      if (route.equals("frames")) {
        ByteArrayOutputStream saved = new ByteArrayOutputStream();
        schema.writeTo(saved);
        kept.add(Schema.readFrom(new ByteArrayInputStream(saved.toByteArray())));
      }
      for (Schema each : kept) {
        assertEquals(List.of("shipped_at"), each.table("sales").laterTimeColumns());
        assertEquals(Map.of(1L, 1.0, 2L, 1.0, 3L, 0.0), counted(each, "sales.shipped_at"));
      }
    }
  }

  /**
   * Each date of a table counts its own sales in a window.
   *
   * <p>Assumptions: January by sale date holds sales 1 and 2 of customer 1 and sale 4 of customer
   * 2, {1: 2, 2: 1, 3: 0}; by ship date sale 1 of customer 1 and sale 3 of customer 2 (sale 4 never
   * ships), {1: 1, 2: 1, 3: 0}.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void onPicksBetweenTwoDatesOfOneTable(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection);
      assertEquals(Map.of(1L, 2.0, 2L, 1.0, 3L, 0.0), counted(schema, "sales.sold_at"));
      assertEquals(Map.of(1L, 1.0, 2L, 1.0, 3L, 0.0), counted(schema, "sales.shipped_at"));
    }
  }

  /**
   * At the end of January the model sees every sale sold by then, cut by the sale date; a ship date
   * after it is blank.
   *
   * <p>Assumptions: sold by January 31, sales 1 to 4; sale 5 is sold February 10. Sale 2 ships
   * February 5, sale 4 never; sales 1 and 3 shipped in January. Sale i's amount is 10 * i.
   */
  @ParameterizedTest
  @ValueSource(strings = {"frames", "duckdb"})
  void aSaleShippedAfterTheAnchorIsSentWithABlankShipDate(String route) throws Exception {
    try (Connection connection = shop()) {
      Request request = PredictiveQuery.parse(
          "PREDICT COUNT(sales.*, 0, 30, days ON sales.sold_at) FOR EACH customers.customer_id")
          .materialize(described(route, connection), MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(List.of(1L, 2L, 3L)).anchorTime(LocalDateTime.of(2024, 1, 31, 0, 0))
              .contextAnchorTime(ANCHOR).build());
      var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
      var sales = (Map<String, Object>) ((Map<String, Object>) ((Map<String, Object>) payload.get("predict"))
          .get("related_tables")).get("sales");
      List<String> columns = (List<String>) sales.get("columns");
      assertTrue(columns.containsAll(List.of("amount", "sold_at", "shipped_at")), columns::toString);
      Map<Long, String> shipped = new TreeMap<>();
      Map<Long, String> sold = new TreeMap<>();
      for (List<Object> row : (List<List<Object>>) sales.get("rows")) {
        // A source sends its own node ID for the key; sale i is the one of amount 10 * i.
        long sale = Math.round(((Number) row.get(columns.indexOf("amount"))).doubleValue() / 10);
        Object ship = row.get(columns.indexOf("shipped_at"));
        shipped.put(sale, ship == null ? "blank" : ship.toString().substring(0, 10));
        sold.put(sale, row.get(columns.indexOf("sold_at")).toString().substring(0, 10));
      }
      assertEquals(Map.of(1L, "2024-01-10", 2L, "blank", 3L, "2024-01-03", 4L, "blank"), shipped);
      assertEquals("2024-01-20", sold.get(2L));
    }
  }
}
