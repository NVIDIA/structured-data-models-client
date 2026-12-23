// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.nio.charset.StandardCharsets;
import java.sql.Connection;
import java.sql.DriverManager;
import java.time.LocalDate;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * An entity filter over a window with no start.
 *
 * <p>{@code WHERE COUNT(events.*, -INF, 0, days) > 0} keeps the entities with an event at or before
 * each example's anchor, however long before. The same filter over a finite window worked; the open
 * one failed with INTERNAL_ERROR, on every aggregation, on the in-memory and the source path alike.
 * Each user's first event comes ten days after the previous user's, and the last ten users have
 * none, so the filter keeps a different set at each anchor. The examples kept are checked against
 * a direct computation, and against the same filter over a finite window longer than all of the
 * data. The same holds along a chain of links: with each event belonging to a session and each
 * session to a user, the filter counts the events each user reaches through its sessions. The same
 * fixture as the Python test of the same name.
 */
@SuppressWarnings("unchecked")
class UnboundedPastWindowFilterTest {
  static final LocalDate START = LocalDate.of(2024, 1, 1);
  static final int USERS = 40, WITH_EVENTS = 30, EVENTS_EACH = 10, CONTEXT = 200;
  /** Longer than all of the data, so it keeps what the open window keeps. */
  static final String COVERING = "-1000";

  /** The first event of user {@code 100 + u}, as days from START; users 130 to 139 have none. */
  static int firstEvent(long uid) {
    return (int) (uid - 100) * 10;
  }

  /** The schema in memory; along a chain, each event refers to its user's session, 1000 above it. */
  static Schema inMemory(boolean chain) {
    int events = WITH_EVENTS * EVENTS_EACH;
    long parentOffset = chain ? 1000 : 0;
    try (RootAllocator allocator = new RootAllocator();
        BigIntVector uid = new BigIntVector("uid", allocator);
        BigIntVector sid = new BigIntVector("sid", allocator);
        BigIntVector sessionUser = new BigIntVector("uid", allocator);
        BigIntVector eid = new BigIntVector("eid", allocator);
        BigIntVector owner = new BigIntVector(chain ? "sid" : "uid", allocator);
        TimeStampMilliVector ts = new TimeStampMilliVector("ts", allocator);
        Float8Vector amt = new Float8Vector("amt", allocator)) {
      uid.allocateNew(USERS);
      for (int u = 0; u < USERS; u++) uid.set(u, 100 + u);
      uid.setValueCount(USERS);
      sid.allocateNew(USERS);
      sessionUser.allocateNew(USERS);
      for (int u = 0; u < USERS; u++) {
        sid.set(u, 1100 + u);
        sessionUser.set(u, 100 + u);
      }
      sid.setValueCount(USERS);
      sessionUser.setValueCount(USERS);
      eid.allocateNew(events);
      owner.allocateNew(events);
      ts.allocateNew(events);
      amt.allocateNew(events);
      int row = 0;
      for (int u = 0; u < WITH_EVENTS; u++) {
        for (int k = 0; k < EVENTS_EACH; k++, row++) {
          eid.set(row, row);
          owner.set(row, 100 + u + parentOffset);
          ts.set(row, START.plusDays(10L * u + 7L * k).toEpochDay() * 86_400_000L);
          amt.set(row, k + 1.0);
        }
      }
      for (FieldVector v : List.<FieldVector>of(eid, owner, ts, amt)) v.setValueCount(events);
      try (Table users = new Table(List.of(uid));
          Table sessionTable = new Table(List.of(sid, sessionUser));
          Table eventTable = new Table(List.of(eid, owner, ts, amt))) {
        Map<String, Table> tables = new LinkedHashMap<>();
        tables.put("users", users);
        if (chain) tables.put("sessions", sessionTable);
        tables.put("events", eventTable);
        Schema schema = Schema.fromData(tables)
            .withPrimaryKey("users", "uid")
            .withPrimaryKey("events", "eid")
            .withTimeColumn("events", "ts");
        if (!chain) {
          return schema.withRelationships(List.of(new Relationship("events", "uid", "users", "uid")));
        }
        return schema.withPrimaryKey("sessions", "sid").withRelationships(List.of(
            new Relationship("events", "sid", "sessions", "sid"),
            new Relationship("sessions", "uid", "users", "uid")));
      }
    }
  }

  /** The schema in DuckDB; along a chain, each event refers to its user's session. */
  static Connection duckDb(boolean chain) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var statement = connection.createStatement()) {
      statement.execute("CREATE TABLE users (uid BIGINT PRIMARY KEY)");
      statement.execute("INSERT INTO users SELECT 100 + u FROM range(" + USERS + ") t(u)");
      String parent = "uid BIGINT REFERENCES users(uid)";
      if (chain) {
        statement.execute(
            "CREATE TABLE sessions (sid BIGINT PRIMARY KEY, uid BIGINT REFERENCES users(uid))");
        statement.execute("INSERT INTO sessions SELECT 1100 + u, 100 + u FROM range(" + USERS + ") t(u)");
        parent = "sid BIGINT REFERENCES sessions(sid)";
      }
      statement.execute("CREATE TABLE events (eid BIGINT PRIMARY KEY, " + parent + ", "
          + "ts TIMESTAMP, amt DOUBLE)");
      statement.execute("INSERT INTO events SELECT u * " + EVENTS_EACH + " + k, "
          + (chain ? 1100 : 100) + " + u, "
          + "TIMESTAMP '2024-01-01' + to_days((10 * u + 7 * k)::INTEGER), k + 1.0 "
          + "FROM range(" + WITH_EVENTS + ") a(u), range(" + EVENTS_EACH + ") b(k)");
    }
    return connection;
  }

  /** One context example: an entity and its anchor as days from START. */
  record Example(long uid, int anchor) {}

  /** The route written before each events column: through sessions on a chain, none otherwise. */
  static String path(boolean chain) {
    return chain ? "sessions.uid -> sessions.sid -> events.sid -> " : "";
  }

  static List<Example> kept(Schema schema, boolean chain, String aggregation, String start) throws Exception {
    String path = path(chain);
    String filter = aggregation.equals("count")
        ? "COUNT(" + path + "events.*, " + start + ", 0, days) > 0"
        : "SUM(" + path + "events.amt, " + start + ", 0, days) > 0";
    Request request = PredictiveQuery
        .parse("PREDICT SUM(" + path + "events.amt, 0, 30, days) FOR EACH users.uid WHERE " + filter)
        .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
            .indices(List.of(101L, 102L)).numContextSamples(CONTEXT).build());
    var payload = (Map<String, Object>) Json.read(request.payloads().get(0).getBytes(StandardCharsets.UTF_8));
    var table = (Map<String, Object>) ((Map<String, Object>) payload.get("context")).get("instance_table");
    List<String> columns = (List<String>) table.get("columns");
    int entity = columns.indexOf("__kumo_entity_ref_0"), anchor = columns.indexOf("__kumo_anchor_time");
    List<Example> out = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows")) {
      int day = (int) (LocalDate.parse(row.get(anchor).toString().substring(0, 10)).toEpochDay()
          - START.toEpochDay());
      out.add(new Example(((Number) row.get(entity)).longValue(), day));
    }
    out.sort(Comparator.comparingInt(Example::anchor).thenComparingLong(Example::uid));
    return out;
  }

  static void assertKeptByADirectCount(List<Example> kept, List<Example> covering) {
    assertFalse(kept.isEmpty());
    for (Example e : kept) {
      assertTrue(e.uid() < 100 + WITH_EVENTS && firstEvent(e.uid()) <= e.anchor(), e::toString);
    }
    // The filter bites: a different number of users is kept at different anchors.
    Map<Integer, Long> perAnchor = new TreeMap<>();
    for (Example e : kept) perAnchor.merge(e.anchor(), 1L, Long::sum);
    assertTrue(new HashSet<>(perAnchor.values()).size() > 1, perAnchor::toString);
    assertEquals(covering, kept);
  }

  @ParameterizedTest
  @CsvSource({"count, false", "sum, false", "count, true", "sum, true"})
  void anUnboundedPastWindowInMemoryKeepsWhatADirectCountKeeps(String aggregation, boolean chain)
      throws Exception {
    Schema schema = inMemory(chain);
    var covering = kept(schema, chain, aggregation, COVERING);
    assertKeptByADirectCount(kept(schema, chain, aggregation, "-INF"), covering);
  }

  @ParameterizedTest
  @CsvSource({"count, false", "sum, false", "count, true", "sum, true"})
  void anUnboundedPastWindowInDuckDbKeepsWhatADirectCountKeeps(String aggregation, boolean chain)
      throws Exception {
    try (Connection connection = duckDb(chain)) {
      Schema schema = Schema.fromSource(DuckDbSource.of(connection));
      var covering = kept(schema, chain, aggregation, COVERING);
      assertKeptByADirectCount(kept(schema, chain, aggregation, "-INF"), covering);
    }
  }
}
