// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * A refusal names the caller's own values, alike on every source: a repeated key shows a value it repeats, and
 * indices naming no row are refused in the same words on frames as on a database. The same cases as
 * {@code test_a_refusal_names_the_callers_values.py}.
 */
class ARefusalNamesTheCallersValuesTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);

  @Test void aRepeatedKeyIsRefusedShowingAValueItRepeats() {
    try (RootAllocator allocator = new RootAllocator()) {
      var k = new BigIntVector("k", allocator);
      k.allocateNew(3);
      k.set(0, 1);
      k.set(1, 1);
      k.set(2, 2);
      k.setValueCount(3);
      var text = new VarCharVector("s", allocator);
      text.allocateNew(3);
      text.set(0, "a".getBytes(StandardCharsets.UTF_8));
      text.set(1, "a".getBytes(StandardCharsets.UTF_8));
      text.set(2, "b".getBytes(StandardCharsets.UTF_8));
      text.setValueCount(3);
      try (Table table = new Table(List.of(k, text))) {
        Schema schema = Schema.fromData(Map.of("t", table));
        var numbers = assertThrows(StructuredDataException.class, () -> schema.withPrimaryKey("t", "k"));
        assertTrue(numbers.getMessage().contains("e.g. 1."), numbers::getMessage);
        var words = assertThrows(StructuredDataException.class, () -> schema.withPrimaryKey("t", "s"));
        assertTrue(words.getMessage().contains("e.g. \"a\"."), words::getMessage);
      }
    }
  }

  static final String[] DDL = {
    "CREATE TABLE c (cid BIGINT)",
    "INSERT INTO c VALUES (10), (11), (12)",
    "CREATE TABLE o (oid BIGINT, cid BIGINT, \"at\" TIMESTAMP)",
  };

  static Schema database(Connection connection) throws Exception {
    try (Statement statement = connection.createStatement()) {
      for (String sql : DDL) statement.execute(sql);
      for (int i = 0; i < 9; i++)
        statement.execute("INSERT INTO o VALUES (" + i + ", " + (10 + i % 3) + ", TIMESTAMP '"
            + ANCHOR.minusDays(i * 5L).toString().replace('T', ' ') + "')");
    }
    return Schema.fromSource(DuckDbSource.of(connection), FromSourceOptions.builder()
        .primaryKey("c", "cid").primaryKey("o", "oid").timeColumn("o", "at")
        .relationships(List.of(new Relationship("o", "cid", "c", "cid"))).build());
  }

  static BigIntVector longs(RootAllocator allocator, String name, long... values) {
    var vector = new BigIntVector(name, allocator);
    vector.allocateNew(values.length);
    for (int i = 0; i < values.length; i++) vector.set(i, values[i]);
    vector.setValueCount(values.length);
    return vector;
  }

  static Schema frames() {
    try (RootAllocator allocator = new RootAllocator()) {
      var at = new TimeStampMilliVector("at", allocator);
      at.allocateNew(9);
      for (int i = 0; i < 9; i++) at.set(i, ANCHOR.minusDays(i * 5L).toInstant(ZoneOffset.UTC).toEpochMilli());
      at.setValueCount(9);
      try (Table c = new Table(List.of(longs(allocator, "cid", 10, 11, 12)));
          Table o = new Table(List.of(longs(allocator, "oid", 0, 1, 2, 3, 4, 5, 6, 7, 8),
              longs(allocator, "cid", 10, 11, 12, 10, 11, 12, 10, 11, 12), at))) {
        Map<String, Table> tables = new LinkedHashMap<>();
        tables.put("c", c);
        tables.put("o", o);
        return Schema.fromData(tables).withPrimaryKey("c", "cid").withPrimaryKey("o", "oid")
            .withTimeColumn("o", "at").withRelationships(List.of(new Relationship("o", "cid", "c", "cid")));
      }
    }
  }

  static String refusal(Schema schema) {
    return assertThrows(StructuredDataException.class, () -> PredictiveQuery
        .parse("PREDICT COUNT(o.*, 0, 30, days) FOR EACH c.cid")
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(List.of(10L, 99L, 98L)).anchorTime(ANCHOR).build())).getMessage();
  }

  @Test void indicesNamingNoRowAreRefusedAlikeOnFramesAndADatabase() throws Exception {
    try (Connection connection = DriverManager.getConnection("jdbc:duckdb:")) {
      String onFrames = refusal(frames());
      String onDatabase = refusal(database(connection));
      assertEquals(onDatabase, onFrames);
      assertTrue(onFrames.contains("99") && onFrames.contains("98"), onFrames);
      assertFalse(onFrames.contains("sanitization"), onFrames);
    }
  }
}
