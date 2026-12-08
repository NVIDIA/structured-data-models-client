// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.time.LocalDate;
import java.util.*;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * The cost-at-scale shapes, small: labels over a fact table of 100,000 rows reached through a hub, a shared parent
 * and the values of a column, on DuckDB, each checked against a direct DuckDB computation over the same tables. The
 * tables come from {@code scale_shapes.sql}; the same cases as {@code test_cost_at_scale.py}.
 */
@SuppressWarnings("unchecked")
class CostAtScaleTest {
  static final Path SQL = Path.of("../packages/structured-data-models-client/tests/data/scale_shapes.sql");
  static final int ROWS = 100_000;
  static final LocalDate PREDICT_AT = LocalDate.of(2024, 1, 1);
  static final LocalDate CONTEXT_AT = LocalDate.of(2023, 10, 1);

  /** A shape: its tables' keys, links, entity, an entity to predict for, and its facts as SQL over e and f. */
  record Shape(Map<String, String> keys, List<Relationship> links, String entity, Object predict, String members) {}

  static final Map<String, Shape> SHAPES = new LinkedHashMap<>();
  static {
    SHAPES.put("hub", new Shape(Map.of("countries", "country_id", "facts", "fact_id"),
        List.of(new Relationship("facts", "country_id", "countries", "country_id")), "countries.country_id", 0L,
        "facts f WHERE f.country_id = e.entity"));
    SHAPES.put("shared parent", new Shape(
        Map.of("branches", "branch_id", "accounts", "account_id", "cards", "card_id", "facts", "fact_id"),
        List.of(new Relationship("facts", "account_id", "accounts", "account_id"),
            new Relationship("accounts", "branch_id", "branches", "branch_id"),
            new Relationship("cards", "branch_id", "branches", "branch_id")),
        "cards.card_id", 0L, "facts f JOIN accounts a ON f.account_id = a.account_id "
            + "JOIN cards c ON c.branch_id = a.branch_id WHERE c.card_id = e.entity"));
    SHAPES.put("per value", new Shape(Map.of("customers", "customer_id", "facts", "fact_id"),
        List.of(new Relationship("facts", "customer_id", "customers", "customer_id")), "customers.country",
        "country_000", "facts f JOIN customers c ON f.customer_id = c.customer_id WHERE c.country = e.entity"));
  }

  /** Each target, its oracle's aggregation, and whether its label is exact. */
  static final Map<String, Map.Entry<String, Boolean>> TARGETS = new LinkedHashMap<>();
  static {
    TARGETS.put("COUNT(facts.*, 0, 30, days)", Map.entry("COUNT(*)", true));
    TARGETS.put("SUM(facts.qty, 0, 30, days)", Map.entry("SUM(f.qty)", true));
    TARGETS.put("SUM(facts.amount, 0, 30, days)", Map.entry("SUM(CAST(f.amount AS FLOAT))", false));
    TARGETS.put("MIN(facts.amount, 0, 30, days)", Map.entry("MIN(f.amount)", true));
    TARGETS.put("MAX(facts.amount, 0, 30, days)", Map.entry("MAX(f.amount)", true));
  }

  static Connection connection;

  /** {@code scale_shapes.sql} at {@code rows} fact rows, as {@code scale_shapes.sizes} sizes the other tables. */
  static List<String> statements(int rows) throws Exception {
    long customers = Math.min(rows / 10, 10_000_000), accounts = Math.min(rows / 100, 1_000_000);
    Map<String, Long> sizes = Map.of("rows", (long) rows, "customers", customers, "accounts", accounts,
        "branches", Math.max(100, accounts / 1000), "cards", customers);
    String text = Files.readAllLines(SQL, StandardCharsets.UTF_8).stream().filter(line -> !line.startsWith("--"))
        .collect(Collectors.joining("\n"));
    for (var size : sizes.entrySet()) text = text.replace("{" + size.getKey() + "}", size.getValue().toString());
    return Arrays.stream(text.split(";")).map(String::strip).filter(s -> !s.isEmpty()).toList();
  }

  @BeforeAll static void tables() throws Exception {
    connection = DriverManager.getConnection("jdbc:duckdb:");
    try (Statement statement = connection.createStatement()) {
      for (String sql : statements(ROWS)) statement.execute(sql);
    }
  }

  @AfterAll static void close() throws Exception {
    connection.close();
  }

  @TestFactory Stream<DynamicTest> eachLabelIsTheDirectComputationOnDuckDb() {
    List<DynamicTest> tests = new ArrayList<>();
    for (var shape : SHAPES.entrySet())
      for (String target : TARGETS.keySet())
        tests.add(DynamicTest.dynamicTest(shape.getKey() + " " + target,
            () -> check(shape.getValue(), target, "PREDICT " + target + " FOR EACH " + shape.getValue().entity())));
    for (var shape : SHAPES.entrySet())
      tests.add(DynamicTest.dynamicTest(shape.getKey() + " open to the past", () -> check(shape.getValue(),
          "SUM(facts.amount, 0, 30, days)", "PREDICT SUM(facts.amount, 0, 30, days) FOR EACH "
              + shape.getValue().entity() + " WHERE COUNT(facts.*, -INF, 0, days) > 0")));
    return tests.stream();
  }

  static void check(Shape shape, String target, String query) throws Exception {
    Schema schema;
    var options = FromSourceOptions.builder().timeColumn("facts", "ts").relationships(shape.links());
    for (var key : shape.keys().entrySet()) options = options.primaryKey(key.getKey(), key.getValue());
    schema = Schema.fromSource(DuckDbSource.of(connection), options.build());
    Request request = PredictiveQuery.parse(query).materialize(schema, MaterializeOptions.builder()
        .model(SdmClient.KUMO_RELATIONAL).indices(List.of(shape.predict())).anchorTime(PREDICT_AT)
        .contextAnchorTime(CONTEXT_AT).build());
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time"),
        label = columns.indexOf("TARGET");
    var rows = (List<List<Object>>) table.get("rows");
    assertFalse(rows.isEmpty(), "the context holds examples");
    String type = shape.predict() instanceof String ? "VARCHAR" : "BIGINT";
    try (Statement statement = connection.createStatement()) {
      statement.execute("CREATE OR REPLACE TEMP TABLE examples (example INTEGER, entity " + type + ", anchor TIMESTAMP)");
    }
    try (PreparedStatement insert = connection.prepareStatement("INSERT INTO examples VALUES (?, ?, CAST(? AS TIMESTAMP))")) {
      for (int at = 0; at < rows.size(); at++) {
        List<Object> row = rows.get(at);
        insert.setInt(1, at);
        if (row.get(entity) instanceof Number n) insert.setLong(2, n.longValue());
        else insert.setString(2, (String) row.get(entity));
        String time = row.get(anchor).toString().replace('T', ' ');
        insert.setString(3, time.length() > 19 ? time.substring(0, 19) : time);
        insert.addBatch();
      }
      insert.executeBatch();
    }
    var aggregation = TARGETS.get(target);
    String window = " AND f.ts > e.anchor AND f.ts <= e.anchor + INTERVAL 30 DAY";
    try (Statement statement = connection.createStatement();
        ResultSet answer = statement.executeQuery("SELECT e.example, (SELECT " + aggregation.getKey() + " FROM "
            + shape.members() + window + ") AS want, (SELECT COALESCE(SUM(ABS(CAST(f.amount AS FLOAT))), 0) FROM "
            + shape.members() + window + ") AS scale FROM examples e ORDER BY e.example")) {
      while (answer.next()) {
        List<Object> row = rows.get(answer.getInt(1));
        double got = ((Number) row.get(label)).doubleValue();
        Object want = answer.getObject(2);
        assertNotNull(want, () -> row.toString());
        double exact = ((Number) want).doubleValue(), rounded = (float) exact;
        if (aggregation.getValue()) assertEquals(rounded, got, 0.0, row::toString);
        else
          assertTrue(Math.abs(got - rounded) <= 1e-6 * Math.max(1, Math.abs(rounded))
              || Math.abs(got - exact) <= 2 * Math.pow(2, -24) * answer.getDouble(3), row::toString);
      }
    }
  }
}
