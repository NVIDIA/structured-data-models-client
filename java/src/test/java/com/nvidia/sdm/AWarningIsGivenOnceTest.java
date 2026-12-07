// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.*;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.*;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Test;

/**
 * A call says each thing it notices once: a ranking with candidates is asked as one question per candidate,
 * and what they notice in common, such as a table no relationship connects, is said once for the call. The
 * same case as {@code test_a_warning_is_given_once.py}.
 */
class AWarningIsGivenOnceTest {
  static final LocalDateTime ANCHOR = LocalDateTime.of(2024, 3, 1, 0, 0);

  static BigIntVector ids(RootAllocator allocator, String name, int n, int modulo) {
    var vector = new BigIntVector(name, allocator);
    vector.allocateNew(n);
    for (int i = 0; i < n; i++) vector.set(i, modulo == 0 ? i : i % modulo);
    vector.setValueCount(n);
    return vector;
  }

  static Table table(FieldVector... columns) {
    return new Table(List.of(columns));
  }

  static Schema described() {
    try (RootAllocator allocator = new RootAllocator()) {
      var at = new TimeStampMilliVector("at", allocator);
      at.allocateNew(20);
      for (int i = 0; i < 20; i++) at.set(i, ANCHOR.plusDays(i * 3L - 30).toInstant(ZoneOffset.UTC).toEpochMilli());
      at.setValueCount(20);
      Map<String, Table> tables = new LinkedHashMap<>();
      tables.put("customers", table(ids(allocator, "cid", 4, 0)));
      tables.put("stores", table(ids(allocator, "sid", 5, 0)));
      tables.put("orders", table(ids(allocator, "oid", 20, 0), ids(allocator, "cid", 20, 4),
          ids(allocator, "sid", 20, 5), at));
      tables.put("notes", table(ids(allocator, "nid", 2, 0)));
      try {
        return Schema.fromData(tables)
            .withPrimaryKey("customers", "cid").withPrimaryKey("stores", "sid")
            .withPrimaryKey("orders", "oid").withPrimaryKey("notes", "nid")
            .withTimeColumn("orders", "at")
            .withRelationships(List.of(new Relationship("orders", "cid", "customers", "cid"),
                new Relationship("orders", "sid", "stores", "sid")));
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  @Test void aRankingSaysWhatItsCandidatesNoticeOnce() throws Exception {
    var schema = described();
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    try {
      PredictiveQuery.parse("PREDICT LIST_DISTINCT(orders.sid, 0, 30, days) RANK TOP 2 FOR EACH customers.cid")
          .materialize(schema, MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL)
              .indices(List.of(0L, 1L)).candidates(List.of(0L, 1L, 2L, 3L, 4L))
              .anchorTime(ANCHOR).contextAnchorTime(ANCHOR.minusDays(10)).build());
    } finally {
      System.setErr(original);
    }
    List<String> said = written.toString(StandardCharsets.UTF_8).lines().filter(l -> !l.isBlank()).toList();
    assertEquals(1, said.stream().filter(line -> line.contains("notes")).count(), said::toString);
    assertEquals(new HashSet<>(said).size(), said.size(), said::toString);
  }

  @Test void rankingReportsCallsAfterDeduplicationAndColdCandidates() throws Exception {
    Request request = PredictiveQuery.parse(RelationalTest.RANK).materialize(
        RelationalTest.fixture(true, true), RelationalTest.options(1L, 2L)
            .anchorTime(java.time.LocalDate.of(2024, 6, 1))
            .candidates(List.of(1L, 1L, 2L, 99L)).build());
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    try (var endpoint = new RelationalTest.Endpoint(); var client = endpoint.client()) {
      assertEquals(2, client.predict(request, SdmClient.KUMO_RELATIONAL).rows());
    } finally {
      System.setErr(original);
    }
    List<String> said = written.toString(StandardCharsets.UTF_8).lines()
        .filter(line -> line.contains("RANKING_CALLS")).toList();
    assertEquals(1, said.size(), written::toString);
    assertTrue(said.get(0).contains("2 model calls, one for each scored candidate"));
  }
}
