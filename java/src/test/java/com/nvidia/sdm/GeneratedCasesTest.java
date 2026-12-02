// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDate;
import java.util.*;
import java.util.stream.Stream;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.table.Table;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * The generated cases Python writes ({@code test_generated_coverage.py}, under {@code
 * packages/structured-data-models-client/tests/data/generated_cases/}), replayed on the Java client:
 * each is refused with the register's code and words where the oracle finds no answer, and otherwise
 * answered with the oracle's task, exactly the entities asked about, and at every context anchor exactly
 * the entities the oracle labels, each label equal in value and in type. A case the Python suite holds
 * as a known gap is skipped with its reason. The design is {@code generated-coverage.md}.
 */
@SuppressWarnings("unchecked")
class GeneratedCasesTest {
  static final Path SAVED =
      Path.of("../packages/structured-data-models-client/tests/data/generated_cases");

  @TestFactory
  Stream<DynamicTest> eachSavedCaseIsAnsweredAsTheOracleSays() throws Exception {
    // Each line is "<stem> <name>": the case's files are named by the stem, a hash of its name.
    List<String> lines = Files.readAllLines(SAVED.resolve("cases.txt"), StandardCharsets.UTF_8);
    assertFalse(lines.isEmpty(), "no saved cases");
    return lines.stream().map(line -> {
      String[] parts = line.split(" ", 2);
      return DynamicTest.dynamicTest(parts[1], () -> replay(parts[0], parts[1]));
    });
  }

  static void replay(String stem, String name) throws Exception {
    var held = (Map<String, Object>) Json.read(Files.readAllBytes(SAVED.resolve(stem + ".json")));
    assertEquals(name, held.get("name"), stem);
    Assumptions.assumeFalse(held.containsKey("known"), () -> "known: " + held.get("known"));
    var expected = (Map<String, Object>) held.get("expected");
    String query = (String) held.get("query");
    StructuredDataException refused = null;
    Request request = null;
    PrintStream original = System.err;
    ByteArrayOutputStream written = new ByteArrayOutputStream();
    System.setErr(new PrintStream(written, true, StandardCharsets.UTF_8));
    try {
      request = materialize(stem, held);
    } catch (StructuredDataException error) {
      refused = error;
    } finally {
      System.setErr(original);
    }
    String said = written.toString(StandardCharsets.UTF_8);
    assertFalse(said.contains("__kumo_"), said);
    if (expected.containsKey("refusal")) {
      assertNotNull(refused, () -> "answered where the oracle refuses (" + expected.get("refusal") + "): " + query);
      String text = refused.getMessage();
      assertFalse(text.contains("__kumo_"), text);
      assertEquals(expected.get("code"), refused.code(), text);
      for (Object words : (List<Object>) expected.get("says"))
        assertTrue(text.contains((String) words), () -> "does not say '" + words + "': " + text);
      var oneOf = (List<Object>) expected.get("one_of");
      if (!oneOf.isEmpty())
        assertTrue(oneOf.stream().anyMatch(words -> text.contains((String) words)),
            () -> "says none of " + oneOf + ": " + text);
      return;
    }
    if (refused != null) fail("refused where the oracle answers: " + query + "\n" + refused);
    String task = (String) expected.get("task");
    List<Request> parts = request.parts().orElse(List.of(request));
    assertEquals(task.equals("ranking"), request.parts().isPresent(), query);
    var labels = (List<Map<String, Object>>) expected.get("labels");
    assertEquals(labels.size(), parts.size(), query);
    Set<String> asked = new TreeSet<>();
    for (Object index : (List<Object>) held.get("indices")) asked.add(key(index));
    for (int at = 0; at < parts.size(); at++) {
      Request part = parts.get(at);
      Set<String> scored = new TreeSet<>();
      List<String> scoredAll = new ArrayList<>();
      Map<String, Map<String, Object>> context = new TreeMap<>();
      for (String payload : part.payloads()) {
        var envelope = (Map<String, Object>) Json.read(payload.getBytes(StandardCharsets.UTF_8));
        Object kind = ((Map<String, Object>) envelope.get("task")).get("kind");
        assertEquals(task.equals("ranking") ? "binary_classification" : task, kind, query);
        for (List<Object> row : rows(envelope, "predict", List.of("__kumo_entity_ref_0"))) {
          scored.add(key(row.get(0)));
          scoredAll.add(key(row.get(0)));
        }
        for (List<Object> row :
            rows(envelope, "context", List.of("__kumo_entity_ref_0", "__kumo_anchor_time", "TARGET"))) {
          String anchor = row.get(1).toString().substring(0, 10);
          Object before = context.computeIfAbsent(anchor, a -> new TreeMap<>()).put(key(row.get(0)), row.get(2));
          assertNull(before, () -> row.get(0) + " twice at " + anchor + ": " + query);
        }
      }
      assertEquals(asked, scored, query);
      assertEquals(asked.size(), scoredAll.size(), query);
      var want = labels.get(at);
      assertEquals(new TreeSet<>(want.keySet()), new TreeSet<>(context.keySet()), "anchors: " + query);
      for (var anchor : want.entrySet()) {
        Map<String, Object> wanted = new TreeMap<>();
        for (List<Object> pair : (List<List<Object>>) anchor.getValue()) {
          wanted.put(key(pair.get(0)), pair.get(1));
        }
        Map<String, Object> got = context.get(anchor.getKey());
        assertEquals(wanted.keySet(), got.keySet(), "entities at " + anchor.getKey() + ": " + query);
        for (var label : wanted.entrySet()) {
          Object value = got.get(label.getKey());
          assertTrue(same(label.getValue(), value),
              () -> label.getKey() + " at " + anchor.getKey() + ": want " + label.getValue() + ", got " + value
                  + " (" + (value == null ? "null" : value.getClass().getSimpleName()) + "): " + query);
        }
      }
    }
  }

  static Request materialize(String stem, Map<String, Object> held) throws Exception {
    byte[] data = Files.readAllBytes(SAVED.resolve(stem + ".arrows"));
    var spans = (Map<String, List<Object>>) held.get("spans");
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (var span : spans.entrySet()) {
          int start = ((Number) span.getValue().get(0)).intValue();
          int length = ((Number) span.getValue().get(1)).intValue();
          tables.put(span.getKey(), read(Arrays.copyOfRange(data, start, start + length), allocator));
        }
        Schema schema = Schema.fromData(tables);
        for (var key : ((Map<String, List<Object>>) held.get("keys")).entrySet())
          schema = schema.withPrimaryKey(key.getKey(), key.getValue().toArray(String[]::new));
        for (var time : ((Map<String, Object>) held.get("times")).entrySet())
          schema = schema.withTimeColumn(time.getKey(), (String) time.getValue());
        List<Relationship> links = new ArrayList<>();
        for (List<Object> link : (List<List<Object>>) held.get("links"))
          links.add(new Relationship((String) link.get(0), (String) link.get(1), (String) link.get(2),
              (String) link.get(3)));
        schema = schema.withRelationships(links);
        for (List<Object> stype : (List<List<Object>>) held.get("stypes"))
          schema = schema.withStype((String) stype.get(0), (String) stype.get(1), (String) stype.get(2));
        var options = MaterializeOptions.builder()
            .model(SdmClient.KUMO_RELATIONAL)
            .indices(values((List<Object>) held.get("indices")))
            .anchorTime(LocalDate.parse((String) held.get("anchor_time")))
            .contextAnchorTime(LocalDate.parse((String) held.get("context_anchor_time")));
        if (held.get("candidates") != null) options.candidates(values((List<Object>) held.get("candidates")));
        return PredictiveQuery.parse((String) held.get("query")).materialize(schema, options.build());
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  static Table read(byte[] stream, RootAllocator allocator) throws Exception {
    try (ArrowStreamReader reader = new ArrowStreamReader(new ByteArrayInputStream(stream), allocator)) {
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      List<FieldVector> columns = new ArrayList<>();
      for (FieldVector vector : root.getFieldVectors()) {
        FieldVector copy = vector.getField().createVector(allocator);
        copy.allocateNew();
        columns.add(copy);
      }
      int rows = 0;
      while (reader.loadNextBatch()) {
        for (int c = 0; c < columns.size(); c++) {
          FieldVector from = root.getVector(c);
          for (int r = 0; r < root.getRowCount(); r++) columns.get(c).copyFromSafe(r, rows + r, from);
        }
        rows += root.getRowCount();
      }
      for (FieldVector column : columns) column.setValueCount(rows);
      try {
        return new Table(columns);
      } finally {
        columns.forEach(FieldVector::close);
      }
    }
  }

  static List<List<Object>> rows(Map<String, Object> envelope, String half, List<String> wanted) {
    var table = (Map<String, Object>) ((Map<String, Object>) envelope.get(half)).get("instance_table");
    var columns = (List<String>) table.get("columns");
    List<List<Object>> out = new ArrayList<>();
    for (List<Object> row : (List<List<Object>>) table.get("rows")) {
      List<Object> picked = new ArrayList<>();
      for (String column : wanted) picked.add(row.get(columns.indexOf(column)));
      out.add(picked);
    }
    return out;
  }

  /** Saved typed values as the Java values the client takes: a Long, a String, a Boolean. */
  static List<Object> values(List<Object> typed) {
    List<Object> out = new ArrayList<>();
    for (Object each : typed) out.add(((Map<String, Object>) each).get("value"));
    return out;
  }

  /** A value with its type, saved ({@code {"type", "value"}}) or as the client's JSON reads it. */
  static String key(Object value) {
    if (value instanceof Map<?, ?> typed) return typed.get("type") + ":" + typed.get("value");
    if (value instanceof Boolean) return "bool:" + value;
    if (value instanceof Long || value instanceof java.math.BigInteger) return "int:" + value;
    if (value instanceof String) return "str:" + value;
    return value.getClass().getSimpleName() + ":" + value;
  }

  /** Equal and of one type; floats at float32 with a tolerance, as {@code generated_oracle.same}. */
  static boolean same(Object want, Object got) {
    var typed = (Map<String, Object>) want;
    if (typed.containsKey("one_of")) {
      for (Object each : (List<Object>) typed.get("one_of")) if (same(each, got)) return true;
      return false;
    }
    String type = (String) typed.get("type");
    Object value = typed.get("value");
    switch (type) {
      case "float": {
        if (!(got instanceof BigDecimal number)) return false;
        double expected = (float) ((Number) value).doubleValue();
        double actual = number.doubleValue();
        return Math.abs(actual - expected) <= Math.max(1e-6 * Math.max(Math.abs(actual), Math.abs(expected)), 1e-6);
      }
      case "int":
        return got instanceof Long && ((Number) value).longValue() == (Long) got;
      case "bool":
        return got instanceof Boolean && value.equals(got);
      case "decimal":
        return got instanceof BigDecimal number && number.compareTo(new BigDecimal((String) value)) == 0;
      default:
        return got instanceof String && value.equals(got);
    }
  }
}
