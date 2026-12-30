// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.sql.DriverManager;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VarCharVector;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class TimestampFormatsTest {
  private static void assertAnchors(Schema schema, LocalDateTime expected) {
    var query = PredictiveQuery.parse("PREDICT events.target FOR EACH events.id");
    try (var result = query.labels(schema, LabelsOptions.builder(8).entityTime().build());
         var anchors = result.getVectorCopy(1)) {
      assertEquals(8, result.getRowCount());
      for (int row = 0; row < result.getRowCount(); row++) {
        assertEquals(expected, anchors.getObject(row));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"frames", "partial", "scan"})
  void frameAndCustomSourceFormatJourneys(String mode) throws Exception {
    try (var allocator = new RootAllocator(); var id = new BigIntVector("id", allocator);
         var clock = new VarCharVector("clock", allocator); var target = new BigIntVector("target", allocator)) {
      List<FieldVector> columns = List.of(id, clock, target);
      columns.forEach(FieldVector::allocateNew);
      for (int row = 0; row < 40; row++) {
        id.setSafe(row, row);
        clock.setSafe(row, "03/04/2024".getBytes(StandardCharsets.US_ASCII));
        target.setSafe(row, row);
      }
      columns.forEach(column -> column.setValueCount(40));
      try (var frame = new org.apache.arrow.vector.table.Table(columns)) {
        if (!mode.equals("frames")) {
          try (var source = new GeneratedCasesTest.TablesSource(Map.of("events", frame), mode.equals("partial"))) {
            var options = FromSourceOptions.builder().primaryKey("events", "id")
                .timeColumn("events", "clock").timestampFormat("events", "clock", "%d/%m/%Y").build();
            assertAnchors(Schema.fromSource(source, options), LocalDateTime.of(2024, 4, 3, 0, 0));
            assertTrue(source.requests.stream().anyMatch(request -> request.name().equals("scan")));
          }
          return;
        }
        Schema schema = Schema.fromData(Map.of("events", frame))
            .withTimestampFormat("events", "clock", "%d/%m/%Y")
            .withPrimaryKey("events", "id").withTimeColumn("events", "clock");
        var bytes = new ByteArrayOutputStream();
        schema.writeTo(bytes);
        Schema restored = Schema.readFrom(new ByteArrayInputStream(bytes.toByteArray()));
        assertEquals("%d/%m/%Y", restored.table("events").column("clock").timestampFormat().orElseThrow());
        assertAnchors(restored, LocalDateTime.of(2024, 4, 3, 0, 0));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"sqlite", "duckdb"})
  void clearEpochFormatRestoresIntegerCalendarClock(String provider) throws Exception {
    boolean sqlite = provider.equals("sqlite");
    try (var connection = DriverManager.getConnection(sqlite ? "jdbc:sqlite::memory:" : "jdbc:duckdb:");
         var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE events(id BIGINT PRIMARY KEY, clock BIGINT, target BIGINT)");
      for (int i = 0; i < 40; i++) {
        statement.executeUpdate("INSERT INTO events VALUES (" + i + ", 20240304, " + i + ")");
      }
      var source = sqlite ? SqliteSource.of(connection) : DuckDbSource.of(connection);
      var options = FromSourceOptions.builder().timeColumn("events", "clock")
          .timestampFormat("events", "clock", "s").build();
      Schema epoch = Schema.fromSource(source, options);
      assertAnchors(epoch, LocalDateTime.ofEpochSecond(20240304, 0, ZoneOffset.UTC));
      assertAnchors(epoch.withTimestampFormat("events", "clock", null), LocalDateTime.of(2024, 3, 4, 0, 0));
    }
  }

  @ParameterizedTest
  @ValueSource(strings = {"sqlite", "duckdb"})
  void formatsControlLabelsAndImmutableEdits(String provider) throws Exception {
    boolean sqlite = provider.equals("sqlite");
    try (var connection = DriverManager.getConnection(sqlite ? "jdbc:sqlite::memory:" : "jdbc:duckdb:");
         var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE events(id BIGINT PRIMARY KEY, clock VARCHAR, target BIGINT)");
      for (int i = 0; i < 40; i++) {
        statement.executeUpdate("INSERT INTO events VALUES (" + i + ", '03/04/2024', " + i + ")");
      }
      var source = sqlite ? SqliteSource.of(connection) : DuckDbSource.of(connection);
      var options = FromSourceOptions.builder().timeColumn("events", "clock")
          .timestampFormat("events", "clock", "%d/%m/%Y").build();
      Schema dayFirst = Schema.fromSource(source, options);
      Schema monthFirst = dayFirst.withTimestampFormat("events", "clock", "%m/%d/%Y");
      assertEquals("%d/%m/%Y", dayFirst.table("events").column("clock").timestampFormat().orElseThrow());
      assertEquals("%m/%d/%Y", monthFirst.table("events").column("clock").timestampFormat().orElseThrow());
      assertAnchors(dayFirst, LocalDateTime.of(2024, 4, 3, 0, 0));
      assertAnchors(monthFirst, LocalDateTime.of(2024, 3, 4, 0, 0));
      assertTrue(monthFirst.withTimestampFormat("events", "clock", null)
          .table("events").column("clock").timestampFormat().isEmpty());
    }
  }
}
