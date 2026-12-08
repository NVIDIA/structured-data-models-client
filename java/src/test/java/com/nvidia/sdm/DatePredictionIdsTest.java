// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.jdbc.ArrowColumns;
import java.sql.DriverManager;
import java.time.*;
import java.time.temporal.ChronoUnit;
import java.util.*;
import java.util.stream.Stream;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

class DatePredictionIdsTest {
  static Stream<Arguments> routes() {
    return Stream.of("frames", "custom", "partial", "duckdb").flatMap(source ->
        (source.equals("duckdb") ? Stream.of("date", "nanos")
            : Stream.of("date", "nanos", "offset", "zoned"))
            .map(kind -> Arguments.of(source, kind)));
  }

  static List<Object> keys(String kind) {
    List<Object> values = new ArrayList<>();
    LocalDateTime first = LocalDateTime.parse("2024-03-01T09:00:00.123456789");
    for (int i = 0; i < 40; i++) {
      var wall = first.plusDays(i);
      values.add(switch (kind) {
        case "date" -> wall.toLocalDate();
        case "offset" -> wall.atOffset(ZoneOffset.ofHoursMinutes(5, 30));
        case "zoned" -> wall.atZone(ZoneId.of("America/New_York"));
        default -> wall;
      });
    }
    return values;
  }

  static Table table(String kind, List<Object> keys, RootAllocator allocator) {
    ArrowType type = kind.equals("date") ? ArrowColumns.DATE32
        : new ArrowType.Timestamp(TimeUnit.NANOSECOND,
            kind.equals("offset") ? "+05:30" : kind.equals("zoned") ? "America/New_York" : null);
    List<Object> at = new ArrayList<>(), amounts = new ArrayList<>();
    for (int i = 0; i < keys.size(); i++) {
      Object key = keys.get(i);
      at.add(key instanceof LocalDate date ? date.toEpochDay()
          : ChronoUnit.NANOS.between(Instant.EPOCH,
              key instanceof ZonedDateTime zone ? zone.toInstant()
              : key instanceof OffsetDateTime offset ? offset.toInstant()
              : ((LocalDateTime) key).toInstant(ZoneOffset.UTC)));
      amounts.add((double) i);
    }
    var schema = new org.apache.arrow.vector.types.pojo.Schema(List.of(
        ArrowColumns.field("at", type, null),
        ArrowColumns.field("amount", ArrowColumns.FLOAT64, null)));
    try (var root = ArrowColumns.batch(schema, List.of(at, amounts), allocator)) {
      return new Table(root.getFieldVectors());
    }
  }

  @ParameterizedTest @MethodSource("routes")
  void materializedTemporalKeysReturnTypedIds(String source, String kind) throws Exception {
    var keys = keys(kind);
    List<Object> picked = List.of(keys.get(2), keys.get(12), keys.get(22));
    try (var allocator = new RootAllocator(); var table = table(kind, keys, allocator);
        var custom = (source.equals("custom") || source.equals("partial"))
            ? new GeneratedCasesTest.TablesSource(Map.of("snapshots", table), source.equals("partial")) : null;
        var sql = source.equals("duckdb") ? DriverManager.getConnection("jdbc:duckdb:") : null;
        var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      Schema schema;
      if (sql != null) {
        try (var statement = sql.createStatement()) {
          String dtype = kind.equals("date") ? "DATE" : "TIMESTAMP_NS";
          statement.execute("CREATE TABLE snapshots (\"at\" " + dtype + ", amount DOUBLE)");
          for (int i = 0; i < keys.size(); i++) statement.execute(
              "INSERT INTO snapshots VALUES (" + dtype + " '" + keys.get(i) + "', " + i + ")");
        }
        schema = Schema.fromSource(DuckDbSource.of(sql));
      } else {
        schema = source.equals("frames") ? Schema.fromData(Map.of("snapshots", table))
            : Schema.fromSource(custom);
      }
      schema = schema.withPrimaryKey("snapshots", "at").withTimeColumn("snapshots", "at")
          .withStype("snapshots", "amount", "numerical");
      String entity = kind.equals("date")
          ? "snapshots.at IN ('2024-03-13', '2024-03-14')"
          : "EACH snapshots.at";
      Request request = PredictiveQuery.parse("PREDICT snapshots.amount FOR " + entity)
          .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(picked).anchorTime(LocalDate.of(2024, 5, 1)).numContextSamples(8).build());
      List<Object> expectedKeys = kind.equals("date") ? List.of(keys.get(12)) : picked;
      assertEquals(expectedKeys.size(), request.predictRows());
      var result = client.predict(request, SdmClient.KUMO_RELATIONAL);
      var items = result.items().stream().sorted(Comparator.comparingLong(PredictionItem::rowIndex)).toList();
      for (int i = 0; i < expectedKeys.size(); i++) {
        Object key = expectedKeys.get(i);
        Object expected = key instanceof OffsetDateTime offset ? offset.toZonedDateTime() : key;
        assertEquals(expected, items.get(i).id());
        assertEquals(5.0 + i, items.get(i).prediction());
      }
    }
  }
}
