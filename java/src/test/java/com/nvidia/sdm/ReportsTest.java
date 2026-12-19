// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;
import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.TimeStampMicroVector;
import org.apache.arrow.vector.VarCharVector;
import org.junit.jupiter.api.Test;

class ReportsTest {
  @Test void metadataIsImmutableAndLocal() {
    Table table = new Table("users", null, List.of(new Column("id", "int64", "ID", null, null)),
        List.of("id"), null, null);
    TableMetadata report = table.metadataReport();
    assertEquals(List.of("id"), report.primaryKey());
    assertEquals("users\n  id: int64, ID (primary key)", report.toText());
    assertThrows(UnsupportedOperationException.class, () -> report.columns().clear());
    assertEquals("empty", new TableMetadata("empty", List.of(), List.of(), null).toText());
  }

  @Test void explanationFreezesUnknownsAndChecksFieldsLazily() {
    Map<String, Object> raw = new LinkedHashMap<>();
    raw.put("summary", "Why"); raw.put("unknown", null);
    raw.put("details", Map.of("warning", "Careful"));
    ExplanationView view = new ExplanationView(raw);
    raw.put("summary", "changed");
    assertEquals("Why\nWarning: Careful", view.toText());
    assertTrue(view.raw().containsKey("unknown"));
    assertNull(view.raw().get("unknown"));
    assertThrows(UnsupportedOperationException.class, () -> view.raw().clear());
    assertNull(view.featureImportance(false));
    ExplanationView malformed = new ExplanationView(Map.of("summary", 1, "cohorts", List.of()));
    assertEquals(List.of(), malformed.cohorts());
    StructuredDataException error = assertThrows(StructuredDataException.class, malformed::summary);
    assertEquals("INVALID_REQUEST", error.code());
    assertEquals("$.summary", error.details().get("path"));
    raw.put("cycle", raw);
    assertThrows(StructuredDataException.class, () -> new ExplanationView(raw));
  }

  @Test void sharedAttributionFixtures() throws Exception {
    Object parsed = com.nvidia.sdm.internal.Json.read(java.nio.file.Files.readAllBytes(
        java.nio.file.Path.of("../tests/fixtures/reports/attribution.json")));
    for (Object entry : (List<?>) parsed) {
      Map<?, ?> fixture = (Map<?, ?>) entry;
      @SuppressWarnings("unchecked")
      ExplanationView view = new ExplanationView((Map<String, Object>) fixture.get("payload"));
      boolean normalize = (Boolean) fixture.get("normalize");
      if (fixture.containsKey("error")) {
        StructuredDataException error = assertThrows(StructuredDataException.class, () -> view.featureImportance(normalize));
        assertEquals("INVALID_REQUEST", error.code(), fixture.get("name").toString());
        assertEquals(fixture.get("error"), error.details().get("path"));
      } else {
        FeatureImportance report = view.featureImportance(normalize);
        if (fixture.get("rows") == null) assertNull(report);
        else {
          List<?> expected = (List<?>) fixture.get("rows");
          assertEquals(normalize, report.normalized());
          assertEquals(expected.size(), report.rows().size());
          for (int i = 0; i < expected.size(); i++) {
            List<?> row = (List<?>) expected.get(i);
            assertEquals(row.get(0), report.rows().get(i).table());
            assertEquals(row.get(1), report.rows().get(i).column());
            assertEquals(((Number) row.get(2)).doubleValue(), report.rows().get(i).score());
          }
        }
      }
    }
  }

  @Test void nonfiniteScoresUseSharedErrors() {
    for (Number score : new Number[]{Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, java.math.BigInteger.TEN.pow(5000)}) {
      ExplanationView view = new ExplanationView(Map.of("format", "kumo_rfm_v2_1", "details",
          Map.of("subgraphs", List.of(Map.of("tables", Map.of("t", Map.of("n", Map.of("cells", Map.of("c", Map.of("score", score))))))))));
      StructuredDataException error = assertThrows(StructuredDataException.class, () -> view.featureImportance(false));
      assertEquals("INVALID_REQUEST", error.code());
      assertEquals("$.details.subgraphs[0].tables.t.n.cells.c.score", error.details().get("path"));
    }
  }

  @Test void sharedMetadataFixture() throws Exception {
    Map<?, ?> fixture = (Map<?, ?>) com.nvidia.sdm.internal.Json.read(java.nio.file.Files.readAllBytes(
        java.nio.file.Path.of("../tests/fixtures/reports/metadata.json")));
    List<TableMetadata> tables = new ArrayList<>();
    for (Object entry : (List<?>) fixture.get("tables")) {
      Map<?, ?> table = (Map<?, ?>) entry;
      List<ColumnMetadata> columns = new ArrayList<>();
      for (Object value : (List<?>) table.get("columns")) {
        Map<?, ?> column = (Map<?, ?>) value;
        columns.add(new ColumnMetadata((String) column.get("name"), (String) column.get("dtype"), (String) column.get("stype")));
      }
      tables.add(new TableMetadata((String) table.get("name"), columns,
          ((List<?>) table.get("primary_key")).stream().map(String.class::cast).toList(), (String) table.get("time_column")));
    }
    assertEquals(fixture.get("text"), new MetadataReport(tables).toText());
    List<LinkMetadata> links = new ArrayList<>();
    for (Object entry : (List<?>) fixture.get("links")) {
      Map<?, ?> link = (Map<?, ?>) entry;
      links.add(new LinkMetadata((String) link.get("source_table"), (String) link.get("source_column"),
          (String) link.get("target_table"), (String) link.get("target_column")));
    }
    assertEquals(fixture.get("link_text"), new LinkReport(links).toText());
  }

  @Test void resultViewReadsOnlyExplanationMetadata() throws Exception {
    org.apache.arrow.vector.types.pojo.Schema schema = new org.apache.arrow.vector.types.pojo.Schema(
        List.of(), Map.of("explanation", "{\"summary\":\"local\",\"unknown\":null}"));
    byte[] bytes = com.nvidia.sdm.internal.ArrowData.ipc(com.nvidia.sdm.internal.ArrowData.reader(
        schema, List.of(), com.nvidia.sdm.internal.ArrowData.allocator()));
    PredictionResult result = new PredictionResult("kumo-relational", "r", Map.of(), List.of(), bytes);
    assertEquals("local", result.explanationView().summary());
    assertEquals("local", result.explanation().get("summary"));
    assertNull(result.explanationView().raw().get("unknown"));
    assertEquals(0, result.rows());
  }
  @Test @SuppressWarnings("unchecked")
  void sharedAccessorPrecedenceAndLazyErrors() throws Exception {
    var fixtures = (List<Map<String, Object>>) com.nvidia.sdm.internal.Json.read(java.nio.file.Files.readAllBytes(
        java.nio.file.Path.of("../tests/fixtures/reports/accessors.json")));
    for (var fixture : fixtures) {
      var view = new ExplanationView((Map<String, Object>) fixture.get("payload"));
      Map<String, java.util.function.Supplier<Object>> fields = Map.of(
          "summary", view::summary, "warnings", view::warnings, "cohorts", view::cohorts, "subgraphs", view::subgraphs);
      for (var field : fields.entrySet()) if (fixture.containsKey(field.getKey()))
        assertEquals(fixture.get(field.getKey()), field.getValue().get(), fixture.get("name").toString());
      if (fixture.containsKey("error_field")) {
        var error = assertThrows(StructuredDataException.class, () -> fields.get(fixture.get("error_field")).get());
        assertEquals("INVALID_REQUEST", error.code());
        assertEquals(fixture.get("error_path"), error.details().get("path"));
      }
    }
  }

  @Test void explanationDepthBoundaryAndReusedContainers() {
    List<Object> shared = new ArrayList<>(List.of(1));
    var view = new ExplanationView(Map.of("left", shared, "right", shared));
    shared.add(2);
    assertEquals(List.of(1), view.raw().get("left"));
    assertEquals(List.of(1), view.raw().get("right"));
    Map<String, Object> payload = Collections.singletonMap("child", null);
    for (int i = 1; i < 128; i++) payload = Map.of("child", payload);
    assertNotNull(new ExplanationView(payload));
    Map<String, Object> tooDeep = Map.of("child", payload);
    var error = assertThrows(StructuredDataException.class, () -> new ExplanationView(tooDeep));
    assertEquals("INVALID_REQUEST", error.code());
    assertEquals("$" + ".child".repeat(129), error.details().get("path"));
  }

  /**
   * Each line says whether its semantic type was inferred or declared, and a key the client picked
   * says so; the report's records hold both. The same case as the Python test of the same name.
   *
   * <p>Assumptions: {@code users}' key is picked from its values; {@code orders}' key is named;
   * {@code segment}'s type is set, and {@code orders.ts} named the time column.
   */
  @Test void theReportSaysWhereEachTypeAndKeyCameFrom() {
    Schema schema = marked();
    MetadataReport report = schema.metadataReport();
    assertEquals(List.of(
        "users",
        "  user_id: int64, ID, type inferred (primary key, inferred)",
        "  segment: string, categorical, type declared",
        "orders",
        "  order_id: int64, ID, type inferred (primary key)",
        "  ts: timestamp[us], timestamp, type declared (time column)"), report.toText().lines().toList());
    assertEquals(List.of(true, false), report.tables().stream().map(TableMetadata::primaryKeyInferred).toList());
    assertEquals(List.of(true, false, true, false), report.tables().stream()
        .flatMap(table -> table.columns().stream()).map(ColumnMetadata::stypeInferred).toList());
  }

  /**
   * A table of a schema reports where its types and key came from, as the schema's report does and
   * as a table of a schema does in Python.
   *
   * <p>Assumptions: the schema of {@link #theReportSaysWhereEachTypeAndKeyCameFrom}.
   */
  @Test void aTableOfASchemaSaysWhereItsTypesAndKeyCameFrom() {
    Schema schema = marked();
    assertEquals(List.of(
        "users",
        "  user_id: int64, ID, type inferred (primary key, inferred)",
        "  segment: string, categorical, type declared"),
        schema.table("users").metadataReport().toText().lines().toList());
    assertEquals(schema.metadataReport().tables(),
        schema.tables().stream().map(Table::metadataReport).toList());
  }

  /**
   * {@code users}, its key picked from its values, {@code segment}'s type set; {@code orders}, its
   * key named and {@code ts} named its time column.
   */
  static Schema marked() {
    Schema schema;
    try (RootAllocator allocator = new RootAllocator()) {
      BigIntVector userId = new BigIntVector("user_id", allocator);
      VarCharVector segment = new VarCharVector("segment", allocator);
      BigIntVector orderId = new BigIntVector("order_id", allocator);
      TimeStampMicroVector ts = new TimeStampMicroVector("ts", allocator);
      for (int i = 0; i < 3; i++) {
        userId.setSafe(i, i + 1);
        segment.setSafe(i, (i == 1 ? "b" : "a").getBytes(StandardCharsets.UTF_8));
      }
      for (int i = 0; i < 4; i++) {
        orderId.setSafe(i, i + 1);
        ts.setSafe(i, LocalDateTime.of(2024, 1, 1 + i, 0, 0).toEpochSecond(ZoneOffset.UTC) * 1_000_000L);
      }
      userId.setValueCount(3); segment.setValueCount(3); orderId.setValueCount(4); ts.setValueCount(4);
      Map<String, org.apache.arrow.vector.table.Table> tables = new LinkedHashMap<>();
      tables.put("users", new org.apache.arrow.vector.table.Table(List.of(userId, segment)));
      tables.put("orders", new org.apache.arrow.vector.table.Table(List.of(orderId, ts)));
      try {
        schema = Schema.fromData(tables).withPrimaryKey("orders", "order_id").withTimeColumn("orders", "ts")
            .withStype("users", "segment", "categorical");
      } finally {
        tables.values().forEach(org.apache.arrow.vector.table.Table::close);
      }
    }
    return schema;
  }
}
