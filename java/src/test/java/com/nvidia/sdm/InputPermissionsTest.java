// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Trace;
import com.nvidia.sdm.provider.DataRequest;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.api.Test;

class InputPermissionsTest {
  /** A custom Source answering as {@code source} does, with catalog sensitivity {@code labels}. */
  private static Source tagged(Source source, Map<String, Map<String, String>> labels) {
    return new Source() {
      public com.nvidia.sdm.provider.Capabilities capabilities() { return source.capabilities(); }
      public Map<String, Map<String, String>> columnSensitivity() { return labels; }
      public org.apache.arrow.vector.ipc.ArrowReader answer(DataRequest request,
          java.util.Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
          org.apache.arrow.memory.BufferAllocator memory) throws Exception {
        return source.answer(request, expected, memory);
      }
    };
  }

  @Test
  void removeBeforeSnapshotAndPreview() throws Exception {
    try (var db = Shop.open("duckdb"); var sql = db.createStatement();
         var allocator = new RootAllocator()) {
      sql.execute("ALTER TABLE users ADD COLUMN email VARCHAR DEFAULT 'private@example.test'");
      sql.execute("CREATE TABLE credentials AS SELECT user_id, 'never-send' AS api_token FROM users");
      try (var users = Readers.readTable(db, "users", allocator);
           var secrets = Readers.readTable(db, "credentials", allocator)) {
        var tables = Map.of("users", users, "credentials", secrets);
        Schema frames = Schema.fromData(tables);
        assertEquals(List.of("users"), frames.tables().stream().map(Table::name).toList());
        var saved = new ByteArrayOutputStream();
        frames.writeTo(saved);
        String bytes = saved.toString(StandardCharsets.ISO_8859_1);
        assertFalse(bytes.contains("private@example.test"));
        assertFalse(bytes.contains("never-send"));
        assertEquals(4, users.getVectorCount());
        var error = assertThrows(StructuredDataException.class,
            () -> new Request(users, users, "age", "regression"));
        assertTrue(error.getMessage().contains("email"));
        try (var source = new GeneratedCasesTest.TablesSource(tables, true)) {
          var schema = Schema.fromSource(
              tagged(source, Map.of("users", Map.of("country", "personal")))).inferLinks();
          assertEquals("ID", schema.table("users").column("user_id").stype());
          assertThrows(StructuredDataException.class, () -> schema.table("users").column("email"));
          int previews = 0;
          for (var request : source.requests) {
            if (request instanceof DataRequest.Describe) continue;
            DataRequest.Relation table;
            List<String> columns;
            if (request instanceof DataRequest.Preview preview) {
              previews++;
              table = preview.table();
              columns = preview.columns();
            } else {
              var scan = assertInstanceOf(DataRequest.Scan.class, request);
              table = scan.table();
              columns = scan.columns();
            }
            assertEquals("users", table.table());
            assertFalse(columns.contains("email"));
            assertFalse(columns.contains("country"));
          }
          assertTrue(previews > 0, "the schema must have previewed the approved columns");
        }
      }
    }
  }

  @Test
  void aSchemaWithEveryTableExcludedIsRefused() throws Exception {
    try (var db = Shop.open("duckdb"); var sql = db.createStatement();
         var allocator = new RootAllocator()) {
      sql.execute("CREATE TABLE credentials AS SELECT user_id, 'never-send' AS api_token FROM users");
      try (var secrets = Readers.readTable(db, "credentials", allocator)) {
        var error = assertThrows(StructuredDataException.class,
            () -> Schema.fromData(Map.of("credentials", secrets)));
        assertEquals("INVALID_REQUEST", error.code());
        assertTrue(error.getMessage().contains("No table remains"), error.getMessage());
        assertTrue(error.getMessage().contains("credentials"), error.getMessage());
      }
    }
  }

  @Test
  void unknownSensitivityLabelsAreRefusedByColumnBeforeAnyRead() throws Exception {
    Field age = new Field("age", new FieldType(true, new ArrowType.Int(64, true), null,
        Map.of("sdm_sensitivity", "Secret")), null);
    try (var db = Shop.open("duckdb"); var allocator = new RootAllocator();
         var vector = age.createVector(allocator);
         var labelled = new org.apache.arrow.vector.table.Table(List.of(vector), 0);
         var users = Readers.readTable(db, "users", allocator)) {
      var frames = assertThrows(StructuredDataException.class,
          () -> Schema.fromData(Map.of("people", labelled)));
      assertEquals("INVALID_REQUEST", frames.code());
      assertTrue(frames.getMessage().contains("people.age"), frames.getMessage());
      try (var source = new GeneratedCasesTest.TablesSource(Map.of("users", users), true)) {
        var catalog = assertThrows(StructuredDataException.class,
            () -> Schema.fromSource(tagged(source, Map.of("users", Map.of("country", "pii")))));
        assertEquals("INVALID_REQUEST", catalog.code());
        assertTrue(catalog.getMessage().contains("users.country"), catalog.getMessage());
        assertTrue(source.requests.isEmpty());
      }
    }
  }

  @Test
  void permissionsRestrictRolesAndSourceReads() throws Exception {
    try (var db = Shop.open("duckdb"); var sql = db.createStatement();
         var allocator = new RootAllocator()) {
      sql.execute("ALTER TABLE users ADD COLUMN email VARCHAR DEFAULT 'private@example.test'");
      sql.execute("CREATE TABLE logins AS SELECT user_id, 'never-send' AS blob_field FROM users");
      var rules = new ColumnPermissions().secret("logins", "blob_field")
          .exclude("users", "country").allowFeature("users", "email", "Predict contact preference")
          .allowKey("users", "user_id", "Match orders");
      var options = FromSourceOptions.builder().table("users").table("logins")
          .primaryKey("users", "user_id").columnPermissions(rules).build();
      List<String> statements = new ArrayList<>();
      Trace previous = Trace.installed();
      Trace.install(new Trace() {
        @Override public void statement(int handle, String text) { statements.add(text); }
      });
      Schema schema;
      try {
        schema = Schema.fromSource(DuckDbSource.of(db), options);
      } finally { Trace.install(previous); }
      assertTrue(statements.stream().anyMatch(text -> text.contains("email")),
          "the approved feature must be read by name");
      for (String text : statements) {
        assertFalse(text.contains("blob_field"), text);
        assertFalse(text.contains("country"), text);
      }
      assertThrows(StructuredDataException.class, () -> schema.table("logins"));
      assertEquals("ID", schema.table("users").column("user_id").stype());
      assertThrows(StructuredDataException.class, () -> schema.withPrimaryKey("users", "age"));
      assertThrows(StructuredDataException.class, () -> schema.table("users").column("country"));
      assertEquals("email", schema.table("users").column("email").name());
      try (var users = Readers.readTable(db, "users", allocator);
           var logins = Readers.readTable(db, "logins", allocator)) {
        var data = Schema.fromData(Map.of("users", users, "logins", logins), rules);
        assertEquals(List.of("users"), data.tables().stream().map(Table::name).toList());
        assertEquals(List.of("user_id", "age", "email"),
            data.table("users").columns().stream().map(Column::name).toList());
        var output = new ByteArrayOutputStream();
        data.writeTo(output);
        assertFalse(output.toString(StandardCharsets.ISO_8859_1).contains("Match orders"));
        Schema restored = Schema.readFrom(new java.io.ByteArrayInputStream(output.toByteArray()));
        assertThrows(StructuredDataException.class, () -> restored.withPrimaryKey("users", "age"));
      }
    }
  }
}
