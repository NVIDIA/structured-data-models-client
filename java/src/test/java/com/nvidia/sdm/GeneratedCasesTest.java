// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import com.nvidia.sdm.provider.Capabilities;
import com.nvidia.sdm.provider.DataRequest;
import com.nvidia.sdm.provider.OptionalRequest;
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
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.Field;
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
 *
 * <p>Each case is replayed twice: over the tables in memory ({@code Schema.fromData}), and over a
 * caller's own {@link Source} written against the public interface alone ({@link TablesSource}, as
 * {@code generated_sources.InMemorySource} in Python), which answers {@code describe} and {@code
 * scan} and leaves every other request to the client's in-memory fallback. Both give the oracle's
 * answer.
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

  @TestFactory
  Stream<DynamicTest> eachSavedCaseIsAnsweredAsTheOracleSaysThroughAJavaSource() throws Exception {
    List<String> lines = Files.readAllLines(SAVED.resolve("cases.txt"), StandardCharsets.UTF_8);
    assertFalse(lines.isEmpty(), "no saved cases");
    return lines.stream().map(line -> {
      String[] parts = line.split(" ", 2);
      return DynamicTest.dynamicTest(parts[1], () -> replay(parts[0], parts[1], true));
    });
  }

  static void replay(String stem, String name) throws Exception {
    replay(stem, name, false);
  }

  static void replay(String stem, String name, boolean throughASource) throws Exception {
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
      request = materialize(stem, held, throughASource);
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

  static Request materialize(String stem, Map<String, Object> held, boolean throughASource)
      throws Exception {
    byte[] data = Files.readAllBytes(SAVED.resolve(stem + ".arrows"));
    var spans = (Map<String, List<Object>>) held.get("spans");
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      TablesSource source = null;
      try {
        for (var span : spans.entrySet()) {
          int start = ((Number) span.getValue().get(0)).intValue();
          int length = ((Number) span.getValue().get(1)).intValue();
          tables.put(span.getKey(), read(Arrays.copyOfRange(data, start, start + length), allocator));
        }
        Schema schema;
        if (throughASource) {
          var given = FromSourceOptions.builder();
          for (String table : tables.keySet()) given.table(table);
          for (var key : ((Map<String, List<Object>>) held.get("keys")).entrySet())
            given.primaryKey(key.getKey(), key.getValue().toArray(String[]::new));
          for (var time : ((Map<String, Object>) held.get("times")).entrySet())
            given.timeColumn(time.getKey(), (String) time.getValue());
          source = new TablesSource(tables);
          schema = Schema.fromSource(source, given.build());
        } else {
          schema = Schema.fromData(tables);
          for (var key : ((Map<String, List<Object>>) held.get("keys")).entrySet())
            schema = schema.withPrimaryKey(key.getKey(), key.getValue().toArray(String[]::new));
          for (var time : ((Map<String, Object>) held.get("times")).entrySet())
            schema = schema.withTimeColumn(time.getKey(), (String) time.getValue());
        }
        List<Relationship> links = new ArrayList<>();
        for (List<Object> link : (List<List<Object>>) held.get("links"))
          links.add(new Relationship((String) link.get(0), (String) link.get(1), (String) link.get(2),
              (String) link.get(3)));
        schema = schema.withRelationships(links);
        for (List<Object> stype : (List<List<Object>>) held.get("stypes"))
          schema = schema.withStype((String) stype.get(0), (String) stype.get(1), (String) stype.get(2));
        if (held.get("ground_truth") instanceof Map<?, ?> groundTruth) {
          // A root can be unavailable as historical model input while its future label is
          // well defined. Check those labels before asserting materialization's refusal.
          var query = PredictiveQuery.parse(((String) held.get("query")).replace(" RANK TOP 2", ""))
              .via((List<String>) held.getOrDefault("via", List.of()));
          for (var anchor : groundTruth.entrySet()) {
            Map<String, Object> wanted = new TreeMap<>();
            for (List<Object> pair : (List<List<Object>>) anchor.getValue())
              wanted.put(key(pair.get(0)), pair.get(1));
            Map<String, Object> actual = new TreeMap<>();
            try (var labels = query.labels(schema, LabelsOptions.builder(1000)
                    .anchorTime(LocalDate.parse((String) anchor.getKey())).build());
                var entities = labels.getVectorCopy(0); var targets = labels.getVectorCopy(2)) {
              for (int row = 0; row < labels.getRowCount(); row++)
                assertNull(actual.put(key(plain(entities.getObject(row))), plain(targets.getObject(row))));
            }
            assertEquals(wanted.keySet(), actual.keySet(), "raw labels at " + anchor.getKey());
            for (var label : wanted.entrySet())
              assertTrue(same(label.getValue(), actual.get(label.getKey())),
                  "raw label " + label.getKey() + " at " + anchor.getKey());
          }
        }
        var options = MaterializeOptions.builder()
            .model(SdmClient.KUMO_RELATIONAL)
            .indices(values((List<Object>) held.get("indices")))
            .anchorTime(LocalDate.parse((String) held.get("anchor_time")))
            .contextAnchorTime(LocalDate.parse((String) held.get("context_anchor_time")));
        if (held.get("candidates") != null) options.candidates(values((List<Object>) held.get("candidates")));
        return PredictiveQuery.parse((String) held.get("query"))
            .via((List<String>) held.getOrDefault("via", List.of())).materialize(schema, options.build());
      } finally {
        if (source != null) source.close();
        tables.values().forEach(Table::close);
      }
    }
  }

  /**
   * A caller's own source over Arrow tables, written against the public {@link Source} interface
   * alone: it answers {@code describe} and {@code scan}, and declares a fallback, so the client
   * answers every other request in memory from scans. It reads times held as text by the client's
   * rules, as a source of text times must, and declares no order of text, since it answers no
   * request that compares text. The partial variant answers previews itself, advertises IN and
   * COMPARE but deliberately returns extra rows for those value filters, and reverses rows in
   * split Arrow batches. NotNull remains exact, as the Source contract requires. Time bounds,
   * sampling, neighbors and lookup still exercise bounded scan fallback. This is a representative
   * custom Source, not an implementation of any external adapter.
   */
  static final class TablesSource implements Source, AutoCloseable {
    private final Map<String, VectorSchemaRoot> tables = new LinkedHashMap<>();
    private final boolean partial;
    final List<DataRequest> requests = new ArrayList<>();

    /** Takes {@code tables}' rows, which it then holds until it is closed. */
    TablesSource(Map<String, Table> tables) {
      this(tables, false);
    }

    TablesSource(Map<String, Table> tables, boolean partial) {
      this.partial = partial;
      tables.forEach((name, table) -> this.tables.put(name, table.toVectorSchemaRoot()));
    }

    @Override
    public void close() {
      tables.values().forEach(VectorSchemaRoot::close);
    }

    @Override
    public Capabilities capabilities() {
      var capabilities = Capabilities.builder()
          .fallback(10_000_000, 1L << 31)
          .textTimes(Capabilities.TextTimes.CLIENT_RULES);
      if (partial) capabilities.answers(OptionalRequest.PREVIEW)
          .filters(DataRequest.FilterKind.IN, DataRequest.FilterKind.COMPARE);
      return capabilities.build();
    }

    @Override
    public ArrowReader answer(
        DataRequest request, Optional<org.apache.arrow.vector.types.pojo.Schema> expected,
        BufferAllocator allocator) throws Exception {
      requests.add(request);
      if (request instanceof DataRequest.Describe describe)
        return describe(describe, expected.orElseThrow(), allocator);
      if (request instanceof DataRequest.Scan scan) return scan(scan, allocator);
      if (partial && request instanceof DataRequest.Preview preview)
        return scan(new DataRequest.Scan(preview.table(), preview.columns(), List.of(),
            OptionalLong.of(preview.limit())), allocator);
      throw new UnsupportedOperationException(request.name());
    }

    private ArrowReader describe(
        DataRequest.Describe request, org.apache.arrow.vector.types.pojo.Schema expected,
        BufferAllocator allocator) throws Exception {
      List<String> names =
          request.tables().isEmpty()
              ? List.copyOf(tables.keySet())
              : request.tables().stream().map(DataRequest.Relation::table).toList();
      try (VectorSchemaRoot root = VectorSchemaRoot.create(expected, allocator)) {
        root.allocateNew();
        int rows = 0;
        switch (request.part()) {
          case TABLES -> {
            for (String table : names) text(root, 0, rows++, table);
          }
          case COLUMNS -> {
            for (Field field : tables.get(names.get(0)).getSchema().getFields()) {
              text(root, 0, rows, field.getName());
              text(root, 1, rows, field.getType().toString());
              ((BitVector) root.getVector(2)).setSafe(rows, 0);
              ((BitVector) root.getVector(3)).setSafe(rows, 0);
              rows++;
            }
          }
          default -> {} // No keys, foreign keys or namespace: the schema names them.
        }
        root.setRowCount(rows);
        return stream(root, allocator);
      }
    }

    private ArrowReader scan(DataRequest.Scan request, BufferAllocator allocator) throws Exception {
      VectorSchemaRoot table = tables.get(request.table().table());
      List<FieldVector> from = new ArrayList<>();
      List<Field> fields = new ArrayList<>();
      for (String column : request.columns()) {
        FieldVector vector = table.getVector(column);
        from.add(vector);
        fields.add(vector.getField());
      }
      ByteArrayOutputStream bytes = new ByteArrayOutputStream();
      try (VectorSchemaRoot root =
          VectorSchemaRoot.create(new org.apache.arrow.vector.types.pojo.Schema(fields), allocator)) {
        root.allocateNew();
        long limit = request.limit().orElse(Long.MAX_VALUE);
        int rows = 0, total = 0;
        try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, bytes)) {
          writer.start();
          for (int index = 0; index < table.getRowCount() && total < limit; index++) {
            int at = partial ? table.getRowCount() - index - 1 : index;
            if (!holds(table, at, request.filters())) continue;
            for (int c = 0; c < from.size(); c++) root.getVector(c).copyFromSafe(at, rows, from.get(c));
            rows++;
            total++;
            if (partial && rows == 7) {
              root.setRowCount(rows);
              writer.writeBatch();
              rows = 0;
            }
          }
          if (rows > 0 || total == 0) {
            root.setRowCount(rows);
            writer.writeBatch();
          }
          writer.end();
        }
      }
      return new ArrowStreamReader(new ByteArrayInputStream(bytes.toByteArray()), allocator);
    }

    /** The partial source widens only value filters; NotNull may never over-return. */
    private boolean holds(
        VectorSchemaRoot table, int row, List<DataRequest.Filter> filters) {
      for (DataRequest.Filter filter : filters) {
        if (filter instanceof DataRequest.NotNull notNull) {
          if (table.getVector(notNull.column()).isNull(row)) return false;
        } else if (!partial || !(filter instanceof DataRequest.KeyIn
            || filter instanceof DataRequest.In || filter instanceof DataRequest.Compare
            || filter instanceof DataRequest.TimeRange)) {
          throw new UnsupportedOperationException(filter.getClass().getSimpleName());
        }
      }
      return true;
    }

    private static void text(VectorSchemaRoot root, int column, int row, String value) {
      ((VarCharVector) root.getVector(column)).setSafe(row, value.getBytes(StandardCharsets.UTF_8));
    }

    /** {@code root}'s rows as an Arrow stream the client reads and closes. */
    private static ArrowReader stream(VectorSchemaRoot root, BufferAllocator allocator)
        throws Exception {
      ByteArrayOutputStream bytes = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, bytes)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      return new ArrowStreamReader(new ByteArrayInputStream(bytes.toByteArray()), allocator);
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
    if (want instanceof List<?> values) {
      return got instanceof List<?> actual
          && values.stream().map(GeneratedCasesTest::key).collect(java.util.stream.Collectors.toSet())
              .equals(actual.stream().map(GeneratedCasesTest::key).collect(java.util.stream.Collectors.toSet()));
    }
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

  /** Arrow's scalars represented as the payload JSON assertions already compare them. */
  private static Object plain(Object value) {
    if (value instanceof org.apache.arrow.vector.util.Text text) return text.toString();
    if (value instanceof Float || value instanceof Double) return new BigDecimal(value.toString());
    if (value instanceof List<?> list) return list.stream().map(GeneratedCasesTest::plain).toList();
    return value;
  }
}
