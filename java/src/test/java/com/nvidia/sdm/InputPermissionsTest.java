// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.provider.DataRequest;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.junit.jupiter.api.Test;

class InputPermissionsTest {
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
          Source tagged = new Source() {
            public com.nvidia.sdm.provider.Capabilities capabilities() { return source.capabilities(); }
            public Map<String, Map<String, String>> columnSensitivity() {
              return Map.of("users", Map.of("country", "personal"));
            }
            public org.apache.arrow.vector.ipc.ArrowReader answer(DataRequest request,
                java.util.Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
                org.apache.arrow.memory.BufferAllocator memory) throws Exception {
              return source.answer(request, expected, memory);
            }
          };
          var schema = Schema.fromSource(tagged).inferLinks();
          assertEquals("ID", schema.table("users").column("user_id").stype());
          assertThrows(StructuredDataException.class, () -> schema.table("users").column("email"));
          for (var request : source.requests) {
            if (request instanceof DataRequest.Preview p) {
              assertEquals("users", p.table().table());
              assertFalse(p.columns().contains("email"));
              assertFalse(p.columns().contains("country"));
            }
          }
        }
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
      var schema = Schema.fromSource(DuckDbSource.of(db), options);
      assertThrows(StructuredDataException.class, () -> schema.table("logins"));
      assertEquals("ID", schema.table("users").column("user_id").stype());
      assertThrows(StructuredDataException.class, () -> schema.withPrimaryKey("users", "age"));
      assertThrows(StructuredDataException.class, () -> schema.table("users").column("country"));
      assertEquals("email", schema.table("users").column("email").name());
      try (var users = Readers.readTable(db, "users", allocator);
           var logins = Readers.readTable(db, "logins", allocator)) {
        var data = Schema.fromData(Map.of("users", users, "logins", logins), rules);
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
