// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static com.nvidia.sdm.Text2PqlExplore.explore;
import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class Text2PqlExploreTest {
  private static final Map<String, Object> COUNTRIES = Map.of(
      "column", "people.country", "rows_read", 8, "sample", true,
      "values", List.of("DE", "US", "IN"), "counts", List.of(3, 3, 2));

  private static FromSourceOptions options() {
    return FromSourceOptions.builder().table("people", "users")
        .primaryKey("people", "user_id").build();
  }

  @ParameterizedTest @ValueSource(strings = {"duckdb", "sqlite"})
  void sqlSourcesReadAnAliasedColumnAndBindTheSearchValue(String database) throws Exception {
    try (var db = Shop.open(database)) {
      var schema = Schema.fromSource(Shop.source(database, db), options());
      assertEquals(COUNTRIES, explore(schema, "people", "country", null));
      assertEquals(List.of(3), explore(schema, "people", "country", "US").get("counts"));
      assertEquals(List.of(), explore(schema, "people", "country", "' OR 1=1 --").get("values"));
      assertThrows(StructuredDataException.class,
          () -> explore(schema.withoutColumn("people", "country"), "people", "country", null));
      var derived = schema.withSqlColumn("people", "adjusted", "age + 1");
      for (String column : List.of("age", "adjusted"))
        assertThrows(StructuredDataException.class, () -> explore(derived, "people", column, "23"));
    }
  }

  @Test void framesBoundBothLookupsAndKeepOnlyShortNonNullValues() throws Exception {
    try (var db = Shop.open("duckdb"); var statement = db.createStatement();
         var allocator = new RootAllocator()) {
      statement.execute("CREATE TABLE items AS SELECT i AS id, CASE WHEN i = 259 THEN 'rare' "
          + "WHEN i = 4100 THEN 'late' WHEN i = 0 THEN repeat('x', 101) WHEN i = 1 THEN NULL "
          + "ELSE 'value' || (i % 21) END AS item FROM range(4200) t(i)");
      try (var table = Readers.readTable(db, "items", allocator)) {
        var schema = Schema.fromData(Map.of("items", table));
        var preview = explore(schema, "items", "item", null);
        assertEquals(256, preview.get("rows_read"));
        var values = (List<?>) preview.get("values");
        assertEquals(20, values.size());
        assertEquals(List.of("value2", "value3"), values.subList(0, 2));
        assertEquals(List.of(13, 13), ((List<?>) preview.get("counts")).subList(0, 2));
        var search = explore(schema, "items", "item", "rare");
        assertEquals(4096, search.get("rows_read"));
        assertEquals(List.of("rare"), search.get("values"));
        for (String match : List.of("late", "x".repeat(101), "null"))
          assertEquals(List.of(), explore(schema, "items", "item", match).get("values"));
      }
    }
  }

  @Test void arrowScalarsUseTheirValueSpellingAndSkipMissingNumbers() throws Exception {
    try (var db = Shop.open("duckdb"); var statement = db.createStatement();
         var allocator = new RootAllocator()) {
      statement.execute("CREATE TABLE readings AS SELECT i AS id, true AS flag, "
          + "DATE '2026-01-15' AS recorded, TIMESTAMP '2026-01-15 12:30:00' AS received, "
          + "CASE WHEN i = 0 THEN 2.25 ELSE 'NaN'::DOUBLE END AS amount, "
          + "CASE WHEN i = 0 THEN '😀' ELSE 'Ｘ' END AS symbol FROM range(2) t(i)");
      try (var table = Readers.readTable(db, "readings", allocator)) {
        var schema = Schema.fromData(Map.of("readings", table));
        assertEquals(List.of("True"), explore(schema, "readings", "flag", null).get("values"));
        assertEquals(List.of("2026-01-15"), explore(schema, "readings", "recorded", null).get("values"));
        assertEquals(List.of("2026-01-15 12:30:00"),
            explore(schema, "readings", "received", null).get("values"));
        assertEquals(List.of("2.25"), explore(schema, "readings", "amount", null).get("values"));
        assertEquals(List.of("Ｘ", "😀"), explore(schema, "readings", "symbol", null).get("values"));
      }
      statement.execute("CREATE TABLE times AS SELECT i AS id, TIME '12:30:00' AS clock FROM range(2) t(i)");
      var source = Schema.fromSource(DuckDbSource.of(db),
          FromSourceOptions.builder().table("times").noTimeColumn("times").build());
      assertEquals(List.of("12:30:00"), explore(source, "times", "clock", null).get("values"));
    }
  }

  /** The partial Source returns reversed seven-row batches, widening every Compare filter. */
  @ParameterizedTest @ValueSource(booleans = {false, true})
  void requestsOnlyAdvertisedCapabilitiesAndRechecksEveryRow(boolean partial) throws Exception {
    try (var db = Shop.open("duckdb"); var allocator = new RootAllocator();
         var table = Readers.readTable(db, "users", allocator);
         var source = new GeneratedCasesTest.TablesSource(Map.of("users", table), partial)) {
      var schema = Schema.fromSource(source, options());
      source.requests.clear();
      assertEquals(COUNTRIES, explore(schema, "people", "country", null));
      if (partial) {
        var preview = assertInstanceOf(DataRequest.Preview.class, source.requests.get(0));
        assertEquals(256, preview.limit());
        assertEquals(List.of("country"), preview.columns());
      } else {
        var scan = assertInstanceOf(DataRequest.Scan.class, source.requests.get(0));
        assertEquals(256, scan.limit().orElseThrow());
        assertTrue(scan.filters().isEmpty());
      }
      assertEquals(Map.of("column", "people.country", "rows_read", 8, "sample", true,
          "values", List.of("US"), "counts", List.of(3)), explore(schema, "people", "country", "US"));
      var scan = assertInstanceOf(DataRequest.Scan.class, source.requests.get(1));
      assertEquals(4096, scan.limit().orElseThrow());
      assertEquals(List.of("country"), scan.columns());
      assertEquals(partial ? List.of(new DataRequest.Compare("country", DataRequest.CompareOp.EQ,
          new DataRequest.Value("US", ArrowType.Utf8.INSTANCE))) : List.of(), scan.filters());
      assertEquals(List.of("23"), explore(schema, "people", "age", "23").get("values"));
      assertTrue(assertInstanceOf(DataRequest.Scan.class, source.requests.get(2)).filters().isEmpty());
      assertEquals(3, source.requests.size());
    }
  }

  /** Vary the live Source's capabilities, permissions and replies after describing its tables. */
  private static final class ChangingSource implements Source {
    final GeneratedCasesTest.TablesSource base;
    Capabilities capabilities;
    Map<String, Map<String, String>> labels = Map.of();
    ArrowReader reply;

    ChangingSource(GeneratedCasesTest.TablesSource base) {
      this.base = base;
      capabilities = base.capabilities();
    }

    public Capabilities capabilities() { return capabilities; }
    public Map<String, Map<String, String>> columnSensitivity() { return labels; }
    public ArrowReader answer(DataRequest request,
        Optional<org.apache.arrow.vector.types.pojo.Schema> expected, BufferAllocator allocator)
        throws Exception {
      if (reply == null) return base.answer(request, expected, allocator);
      var next = reply;
      reply = null;
      return next;
    }
  }

  @Test void permissionsAndMandatoryFiltersAreCheckedBeforeReading() throws Exception {
    try (var db = Shop.open("duckdb"); var allocator = new RootAllocator();
         var table = Readers.readTable(db, "users", allocator)) {
      var rules = new ColumnPermissions().allowKey("people", "user_id", "Match orders")
          .allowFeature("people", "country", "Predict demand").exclude("people", "age");
      var frames = Schema.fromData(Map.of("people", table), rules);
      try (var base = new GeneratedCasesTest.TablesSource(Map.of("users", table), true)) {
        var source = new ChangingSource(base);
        var schema = Schema.fromSource(source, FromSourceOptions.builder().table("people", "users")
            .primaryKey("people", "user_id").columnPermissions(rules).build());
        source.labels = Map.of("users", Map.of("country", "personal"));
        for (var input : List.of(schema, frames)) {
          assertEquals(COUNTRIES, explore(input, "people", "country", null));
          base.requests.clear();
          for (String column : List.of("age", "user_id")) {
            assertThrows(StructuredDataException.class, () -> explore(input, "people", column, "0"));
            assertThrows(StructuredDataException.class, () -> explore(input, "people", column, null));
          }
          assertTrue(base.requests.isEmpty());
        }
        source.labels = Map.of("users", Map.of("age", "secret"));
        assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", null));
        source.labels = Map.of();
        source.capabilities = base.capabilities().toBuilder()
            .semanticModel(new Capabilities.SemanticModel("restricted", false)).build();
        assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", "US"));
        assertTrue(base.requests.isEmpty());
      }
    }
  }

  @Test void enforcesCurrentSourceBudgetsAndWithholdsMalformedResponses() throws Exception {
    try (var db = Shop.open("duckdb"); var allocator = new RootAllocator();
         var table = Readers.readTable(db, "users", allocator);
         var base = new GeneratedCasesTest.TablesSource(Map.of("users", table), true)) {
      var source = new ChangingSource(base);
      var schema = Schema.fromSource(source, options());
      base.requests.clear();
      source.labels = Map.of("users", Map.of("country", "personal"));
      assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", null));
      assertTrue(base.requests.isEmpty());
      source.labels = Map.of();
      source.capabilities = base.capabilities().toBuilder().fallback(3, 512).build();
      assertEquals(3, explore(schema, "people", "country", "DE").get("rows_read"));
      assertEquals(3, ((DataRequest.Scan) base.requests.get(0)).limit().orElseThrow());
      source.capabilities = base.capabilities().toBuilder().fallback(100, 8).build();
      assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", null));
      source.capabilities = base.capabilities().toBuilder().fallback(3, 512).build();
      source.reply = base.answer(new DataRequest.Preview(new DataRequest.Relation(List.of("users")),
          List.of("country"), 8), Optional.empty(), allocator);
      var clipped = explore(schema, "people", "country", null);
      assertEquals(3, clipped.get("rows_read"));
      assertEquals(List.of(1, 1, 1), clipped.get("counts"));
      source.capabilities = base.capabilities();
      source.reply = dictionary(allocator, "DE");
      assertEquals(List.of(256), explore(schema, "people", "country", null).get("counts"));
      source.reply = dictionary(allocator, "x".repeat(1025));
      var failure = assertThrows(StructuredDataException.class,
          () -> explore(schema, "people", "country", null));
      assertEquals("PROVIDER_ERROR", failure.code());
      assertEquals("Column preview unavailable", failure.getMessage());
      assertNull(failure.getCause());
    }
  }

  @Test void refusesColumnSwitchesAndNestedValuesWithoutRetryingTheRead() throws Exception {
    try (var db = Shop.open("duckdb"); var allocator = new RootAllocator();
         var table = Readers.readTable(db, "users", allocator);
         var base = new GeneratedCasesTest.TablesSource(Map.of("users", table), true)) {
      var source = new ChangingSource(base);
      var schema = Schema.fromSource(source, options());
      base.requests.clear();
      source.reply = new ArrowReader(allocator) {
        private final VectorSchemaRoot other = VectorSchemaRoot.of(new VarCharVector("note", allocator));
        private int page;
        @Override public VectorSchemaRoot getVectorSchemaRoot() throws IOException {
          return page == 2 ? other : super.getVectorSchemaRoot();
        }
        @Override public boolean loadNextBatch() throws IOException {
          if (++page > 2) return false;
          var root = getVectorSchemaRoot();
          ((VarCharVector) root.getVector(0)).setSafe(0, "private".getBytes(StandardCharsets.UTF_8));
          root.setRowCount(1);
          return true;
        }
        @Override public long bytesRead() { return 0; }
        @Override protected void closeReadSource() { other.close(); }
        @Override protected org.apache.arrow.vector.types.pojo.Schema readSchema() {
          return new org.apache.arrow.vector.types.pojo.Schema(
              List.of(Field.nullable("country", ArrowType.Utf8.INSTANCE)));
        }
      };
      assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", "private"));
      var nested = new org.apache.arrow.vector.types.pojo.Schema(
          List.of(Field.nullable("country", ArrowType.Struct.INSTANCE)));
      source.reply = com.nvidia.sdm.internal.ArrowData.reader(nested, List.of(), allocator);
      assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", null));
      var secret = new org.apache.arrow.vector.types.pojo.Schema(List.of(new Field("country",
          new FieldType(true, ArrowType.Utf8.INSTANCE, null, Map.of("sdm_sensitivity", "secret")), null)));
      source.reply = com.nvidia.sdm.internal.ArrowData.reader(secret, List.of(), allocator);
      assertThrows(StructuredDataException.class, () -> explore(schema, "people", "country", null));
      assertTrue(base.requests.isEmpty());
    }
  }

  /** The encoded buffers fit the budget. Decoding the second page takes it over 256 KiB. */
  private static ArrowReader dictionary(BufferAllocator allocator, String word) {
    return new ArrowReader(allocator) {
      int page;
      @Override public boolean loadNextBatch() throws IOException {
        if (page++ == 2) return false;
        var root = getVectorSchemaRoot();
        var ids = (IntVector) root.getVector(0);
        for (int i = 0; i < 128; i++) ids.setSafe(i, 0);
        root.setRowCount(128);
        var words = (VarCharVector) lookup(7L).getVector();
        words.setSafe(0, word.getBytes(StandardCharsets.UTF_8));
        words.setValueCount(1);
        return true;
      }
      @Override public long bytesRead() { return 0; }
      @Override protected void closeReadSource() {}
      @Override protected org.apache.arrow.vector.types.pojo.Schema readSchema() {
        return new org.apache.arrow.vector.types.pojo.Schema(List.of(new Field("country",
            new FieldType(true, ArrowType.Utf8.INSTANCE,
                new DictionaryEncoding(7L, false, new ArrowType.Int(32, true))), null)));
      }
    };
  }
}
