// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.sql.Connection;
import java.sql.DriverManager;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * A link of several columns pairs each source column with the target column it names: {@code
 * Relationship.of("Sales", pairs, "Budget")}. Nothing is read from the order of two lists. The
 * same cases as the Python test of the same name; here the sales name their budget by columns
 * named unlike the key's, so only the pairs declare the link.
 */
class RelationshipPairsTest {
  /** A sale's budget, by its store and its period: Budget is keyed by (StoreKey, Month). */
  static final Relationship PAIRS = Relationship.of("Sales", pairs("Store", "StoreKey", "Period", "Month"), "Budget");
  /** The link of pairs as the report and the schema's text write it. */
  static final String WRITTEN = "Sales (Store, Period) -> Budget (StoreKey, Month)";

  /** {@code columns} as pairs in the order given: each source column, then the column it names. */
  static Map<String, String> pairs(String... columns) {
    Map<String, String> pairs = new LinkedHashMap<>();
    for (int at = 0; at < columns.length; at += 2) pairs.put(columns[at], columns[at + 1]);
    return pairs;
  }

  /** Budget rows keyed by store and month; six sales naming one each by their store and period. */
  static Connection shop() throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE Budget (BudgetKey BIGINT, StoreKey BIGINT, \"Month\" VARCHAR, Target DOUBLE)");
      statement.execute("INSERT INTO Budget VALUES (0, 1, 'a', 1.0), (1, 1, 'b', 2.0), (2, 2, 'a', 3.0)");
      statement.execute("CREATE TABLE Sales AS SELECT i::BIGINT SaleKey, [1, 1, 2, 2, 1, 2][i + 1]::BIGINT Store, "
          + "['a', 'b', 'a', 'a', 'a', 'a'][i + 1] Period, 1.0::DOUBLE Amount, "
          + "TIMESTAMP '2024-03-01' + i * INTERVAL '1 day' \"At\" FROM range(6) t(i)");
    }
    return connection;
  }

  /** The shop's schema on {@code route}, keyed and timed, with {@code links}. */
  static Schema described(String route, Connection connection, List<Relationship> links) throws Exception {
    if (route.equals("duckdb")) {
      return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
          .primaryKey("Budget", "StoreKey", "Month").primaryKey("Sales", "SaleKey").timeColumn("Sales", "At")
          .relationships(links).build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : List.of("Budget", "Sales")) tables.put(name, Readers.readTable(connection, name, allocator));
        return Schema.fromData(tables).withPrimaryKey("Budget", "StoreKey", "Month")
            .withPrimaryKey("Sales", "SaleKey").withTimeColumn("Sales", "At").withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** A diagram's labels as text: each is written one character at a time, as {@code #code;}. */
  static String read(String mermaid) {
    return Pattern.compile("#(\\d+);").matcher(mermaid)
        .replaceAll(found -> Matcher.quoteReplacement(Character.toString(Integer.parseInt(found.group(1)))));
  }

  /**
   * The pairs are kept read-only in the order given. A link of several columns has no one source or
   * target column, and its text writes the pairs.
   *
   * <p>Assumptions: the pairs are given store first.
   */
  @Test void thePairsAreReadOnlyAndKeptInTheOrderGiven() {
    assertEquals(List.of("Store", "Period"), List.copyOf(PAIRS.columns().keySet()));
    assertEquals(List.of("StoreKey", "Month"), List.copyOf(PAIRS.columns().values()));
    assertThrows(UnsupportedOperationException.class, () -> PAIRS.columns().put("Other", "Month"));
    assertThrows(IllegalStateException.class, PAIRS::sourceColumn);
    assertThrows(IllegalStateException.class, PAIRS::targetColumn);
    assertEquals("Relationship[sourceTable=Sales, columns={Store=StoreKey, Period=Month}, targetTable=Budget]",
        PAIRS.toString());
  }

  /**
   * Equality and hashing ignore the order of the pairs; the record's own constructor builds the same
   * link as {@code of}.
   *
   * <p>Assumptions: the second relationship gives the same two pairs, period first.
   */
  @Test void pairsInAnotherOrderAreTheSameRelationship() {
    Relationship other = new Relationship("Sales", pairs("Period", "Month", "Store", "StoreKey"), "Budget");
    assertEquals(PAIRS, other);
    assertEquals(PAIRS.hashCode(), other.hashCode());
    assertEquals(1, new HashSet<>(List.of(PAIRS, other)).size());
  }

  /**
   * A link of one column answers its two columns and holds them as its one pair; one pair given to
   * {@code of} is the same link, and its text is unchanged.
   *
   * <p>Assumptions: none beyond the columns named.
   */
  @Test void aLinkOfOneColumnIsOnePair() {
    Relationship one = new Relationship("Sales", "Store", "Stores", "StoreKey");
    assertEquals("Store", one.sourceColumn());
    assertEquals("StoreKey", one.targetColumn());
    assertEquals(Map.of("Store", "StoreKey"), one.columns());
    assertEquals(one, Relationship.of("Sales", Map.of("Store", "StoreKey"), "Stores"));
    assertEquals("Relationship[sourceTable=Sales, sourceColumn=Store, targetTable=Stores, targetColumn=StoreKey]",
        one.toString());
  }

  /**
   * A relationship pairs at least one column.
   *
   * <p>Assumptions: none.
   */
  @Test void aRelationshipOfNoPairIsRefused() {
    assertThrows(IllegalArgumentException.class, () -> Relationship.of("Sales", Map.of(), "Budget"));
  }

  /**
   * A declared link of pairs is kept on each route: listed with the relationships, written by its
   * columns in the report and in the schema's text, and drawn as one edge from its columns.
   *
   * <p>Assumptions: the sales' columns are named unlike the key's, so no name finds the link.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aDeclaredLinkOfPairsIsKeptListedAndDrawn(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection, List.of(PAIRS));
      assertEquals(List.of(PAIRS), schema.relationships());
      assertEquals(List.of("StoreKey", "Month"), schema.table("Budget").primaryKey());
      assertEquals(WRITTEN, schema.linkReport().toText());
      assertTrue(schema.toString().contains("composite links=[" + WRITTEN + "]"), schema::toString);
      String drawn = read(schema.toMermaid());
      List<String> edges = drawn.lines().filter(line -> line.contains("-->")).toList();
      assertEquals(1, edges.size(), drawn);
      assertTrue(edges.get(0).contains("(Store, Period) → (StoreKey, Month) (many to one)"), drawn);
      for (String column : List.of("Store", "Period"))
        assertTrue(Pattern.compile(column + ": [^<\\[]+ \\[FK\\]").matcher(drawn).find(), drawn);
    }
  }

  /**
   * A declared link of pairs has the origin {@code declared}.
   *
   * <p>Assumptions: the link of pairs is the shop's only link.
   */
  @ParameterizedTest @ValueSource(strings = {"frames", "duckdb"})
  void aDeclaredLinkOfPairsHasTheOriginDeclared(String route) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described(route, connection, List.of(PAIRS));
      assertEquals(List.of(new RelationshipOrigin(PAIRS, "declared")), schema.linkOrigins());
    }
  }

  /**
   * {@code withoutRelationship} removes a link of pairs and {@code withRelationship} adds it back,
   * each on a new schema; added with its pairs in another order, it is read back in the key's order.
   *
   * <p>Assumptions: the schema is built from frames.
   */
  @Test void aLinkOfPairsIsRemovedAndAddedAgain() throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described("frames", connection, List.of(PAIRS));
      Schema without = schema.withoutRelationship(PAIRS);
      Schema again = without.withRelationship(
          Relationship.of("Sales", pairs("Period", "Month", "Store", "StoreKey"), "Budget"));
      assertEquals(List.of(), without.relationships());
      assertEquals(List.of(PAIRS), again.relationships());
      assertEquals(List.of("Store", "Period"), List.copyOf(again.relationships().get(0).columns().keySet()));
      assertEquals(List.of(PAIRS), schema.relationships());
    }
  }

  /**
   * Relationships set without a link of pairs leave it out.
   *
   * <p>Assumptions: the schema holds only the link of pairs.
   */
  @Test void relationshipsSetWithoutALinkOfPairsLeaveItOut() throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described("frames", connection, List.of(PAIRS));
      assertEquals(List.of(), schema.withRelationships(List.of()).relationships());
    }
  }

  /**
   * An edit that leaves out a link of pairs, a new key for its target or one of its columns left
   * out, takes it from the relationships and from the report.
   *
   * <p>Assumptions: the schema is on DuckDB, where a column can be left out; {@code
   * Budget.BudgetKey} holds a distinct value on every row.
   */
  @ParameterizedTest @ValueSource(strings = {"key", "column"})
  void anEditThatLeavesOutALinkOfPairsTakesItFromTheList(String edit) throws Exception {
    try (Connection connection = shop()) {
      Schema schema = described("duckdb", connection, List.of(PAIRS));
      Schema edited = edit.equals("key") ? schema.withPrimaryKey("Budget", "BudgetKey")
          : schema.withoutColumn("Sales", "Period");
      assertEquals(List.of(), edited.relationships());
      assertEquals("", edited.linkReport().toText());
    }
  }
}
