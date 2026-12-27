// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.ArrowData;
import com.nvidia.sdm.internal.Json;
import com.sun.net.httpserver.HttpServer;
import java.math.BigDecimal;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.table.Table;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.junit.jupiter.api.Test;

/** Public Arrow Table journeys through JNI, Rust policies and actual HTTP. */
class TabularTest {
  static Table table(RootAllocator allocator, boolean target, long... ids) {
    List<FieldVector> vectors = new ArrayList<>();
    BigIntVector id = new BigIntVector("id", allocator);
    Float8Vector feature = new Float8Vector("x", allocator);
    id.allocateNew(ids.length); feature.allocateNew(ids.length);
    for (int i = 0; i < ids.length; i++) { id.setSafe(i, ids[i]); feature.setSafe(i, ids[i] * 2.5); }
    id.setValueCount(ids.length); feature.setValueCount(ids.length);
    vectors.add(id); vectors.add(feature);
    if (target) {
      Float8Vector y = new Float8Vector("y", allocator); y.allocateNew(ids.length);
      for (int i = 0; i < ids.length; i++) y.setSafe(i, ids[i] * 10.5);
      y.setValueCount(ids.length); vectors.add(y);
    }
    return new Table(vectors);
  }

  static final class Endpoint implements AutoCloseable {
    final HttpServer server;
    final List<Map<String, Object>> calls = new ArrayList<>();
    final List<Integer> deleteBodySizes = new ArrayList<>();
    int creates;
    int deletes;
    boolean failDelete;
    int deleteFailuresRemaining;
    boolean wrongId;
    boolean gradients;
    Endpoint() throws Exception {
      server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
      server.createContext("/", exchange -> {
        try {
          String path = exchange.getRequestURI().getPath();
          if (exchange.getRequestMethod().equals("DELETE")) {
            deleteBodySizes.add(exchange.getRequestBody().readAllBytes().length);
            deletes++;
            if (failDelete || deleteFailuresRemaining-- > 0) { exchange.sendResponseHeaders(400, -1); return; }
            exchange.sendResponseHeaders(204, -1); return;
          }
          @SuppressWarnings("unchecked") Map<String,Object> body = (Map<String,Object>)Json.read(exchange.getRequestBody().readAllBytes());
          calls.add(body);
          byte[] answer;
          if (path.equals("/v1/sessions")) {
            creates++; answer = Json.write(Map.of("session_id", "s" + creates));
          } else {
            @SuppressWarnings("unchecked") Map<String,Object> predict = (Map<String,Object>)body.get("predict");
            @SuppressWarnings("unchecked") Map<String,Object> table = (Map<String,Object>)predict.get("instance_table");
            List<?> rows = (List<?>)table.get("rows");
            List<Object> predictions = new ArrayList<>();
            for (int at = rows.size() - 1; at >= 0; at--) {
              Map<String,Object> row = new java.util.LinkedHashMap<>();
              row.put("row_index", at); row.put("prediction", 42.5);
              if (wrongId) row.put("id", "[99999]");
              if (gradients) row.put("explanation",Map.of("format","sdm_gradient_v1","details",Map.of(
                  "input_space","preprocessed_numerical","outputs",List.of(Map.of("kind","prediction","statistic","mean")),
                  "instance_table",Map.of("row_indices",List.of(at),"columns",List.of("x"),"gradients",List.of(List.of(List.of(0.25)))),
                  "related_tables",Map.of())));
              predictions.add(row);
            }
            answer = Json.write(Map.of("object", "prediction.response", "id", "r1",
                "model", "kumo-tabular", "metadata", Map.of(), "predictions", predictions));
          }
          exchange.sendResponseHeaders(200, answer.length);
          exchange.getResponseBody().write(answer);
        } catch (Exception e) {
          byte[] error = e.toString().getBytes(StandardCharsets.UTF_8);
          exchange.sendResponseHeaders(500, error.length); exchange.getResponseBody().write(error);
        } finally { exchange.close(); }
      });
      server.start();
    }
    String url() { return "http://127.0.0.1:" + server.getAddress().getPort(); }
    @Override public void close() { server.stop(0); }
  }

  @Test void textCannotReplaceBooleanTimestampOrAmount() {
    for (String name : List.of("active", "joined", "amount")) {
      try (RootAllocator allocator = new RootAllocator();
          FieldVector feature = switch (name) {
            case "active" -> new org.apache.arrow.vector.BitVector(name, allocator);
            case "joined" -> new org.apache.arrow.vector.TimeStampMicroTZVector(name, allocator, "UTC");
            default -> new BigIntVector(name, allocator);
          };
          var y = new Float8Vector("y", allocator);
          var text = new VarCharVector(name, allocator)) {
        feature.allocateNew(); y.allocateNew(2); text.allocateNew();
        for (int i = 0; i < 2; i++) {
          if (feature instanceof org.apache.arrow.vector.BitVector active) active.setSafe(i, i);
          else if (feature instanceof BigIntVector amount) amount.setSafe(i, i);
          else ((org.apache.arrow.vector.TimeStampMicroTZVector) feature).setSafe(i, 1_700_000_000_000_000L + i);
          y.setSafe(i, i * 1.5);
        }
        text.setNull(0);
        text.setSafe(1, Map.of("active", "false", "joined", "2026-01-04", "amount", "12.50")
            .get(name).getBytes(StandardCharsets.UTF_8));
        feature.setValueCount(2); y.setValueCount(2); text.setValueCount(2);
        try (Table context = new Table(List.of(feature, y)); Table score = new Table(List.of(text))) {
          var error = assertThrows(StructuredDataException.class,
              () -> new Request(context, score, "y", "regression"));
          assertTrue(error.getMessage().contains(name) && error.getMessage().contains("string"), error.getMessage());
          assertFalse(error.getMessage().contains("pd.to_numeric"), error.getMessage());
        }
      }
    }
  }

  @Test void floatIndexSelectsItsExactValueInADoubleColumn() throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      var id = new Float8Vector("id", allocator);
      var y = new Float8Vector("y", allocator);
      id.allocateNew(4); y.allocateNew(4);
      id.setSafe(0, 0.2); id.setSafe(1, 0.2f); id.setSafe(2, 0.3); id.setSafe(3, 0.4);
      for (int i = 0; i < 4; i++) y.setSafe(i, i + 0.5);
      id.setValueCount(4); y.setValueCount(4);
      try (Table data = new Table(List.of(id, y))) {
        var schema = Schema.fromData(Map.of("data", data)).withPrimaryKey("data", "id");
        var request = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id")
            .materialize(schema, MaterializeOptions.builder().indices(0.2f).build());
        try (ArrowReader reader = ArrowData.reader(request.predictData(), allocator)) {
          assertTrue(reader.loadNextBatch());
          assertEquals((double) 0.2f, ((Float8Vector) reader.getVectorSchemaRoot().getVector("id")).get(0));
        }
      }
    }
  }

  @Test void floatingIndicesMustIdentifyOneIntegerBeforeLookup() {
    try (RootAllocator allocator = new RootAllocator();
        Table data = table(allocator, true, 1, 2, 16777216, 9007199254740992L)) {
      var schema = Schema.fromData(Map.of("data", data)).withPrimaryKey("data", "id");
      var query = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id");
      for (Number id : List.of((float) 16777217, (double) 9007199254740993L)) {
        var error = assertThrows(StructuredDataException.class,
            () -> query.materialize(schema, MaterializeOptions.builder().indices(id).build()));
        assertTrue(error.getMessage().contains("integer"), error.getMessage());
      }
      for (List<Number> ids : List.of(List.<Number>of((float) 16777217), List.<Number>of(1, (float) 16777217))) {
        var error = assertThrows(StructuredDataException.class, () -> query.materialize(schema,
            MaterializeOptions.builder().model(SdmClient.KUMO_RELATIONAL).indices(ids).build()));
        assertTrue(error.getMessage().contains("float32"), error.getMessage());
      }
      assertEquals(1, query.materialize(schema,
          MaterializeOptions.builder().indices(2.0).build()).predictRows());
    }
  }

  @Test void numericScoringRespectsUnsignedKeys() throws Exception {
    try (RootAllocator allocator = new RootAllocator();
        var id = new org.apache.arrow.vector.UInt8Vector("id", allocator);
        var x = new Float8Vector("x", allocator); var y = new Float8Vector("y", allocator)) {
      for (int row = 0; row < 3; row++) {
        id.setSafe(row, row == 2 ? Long.MIN_VALUE : row + 1L);
        x.setSafe(row, row);
        y.setSafe(row, 2 * row);
      }
      id.setValueCount(3); x.setValueCount(3); y.setValueCount(3);
      try (Table data = new Table(List.of(id, x, y));
          var floating = new Float8Vector("id", allocator);
          var scaled = new org.apache.arrow.vector.DecimalVector("id", allocator, 20, 2)) {
        var schema = Schema.fromData(Map.of("data", data)).withPrimaryKey("data", "id")
            .withStype("data", "y", "numerical");
        var query = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id");
        assertEquals("string", schema.table("data").column("id").dtype());
        var error = assertThrows(StructuredDataException.class,
            () -> query.materialize(schema, MaterializeOptions.builder().indices(1.0e19).build()));
        assertTrue(error.getMessage().contains("unsafe float64"), error.getMessage());

        // The last ID widens the column to text. Numeric 1.0 and 1.00
        // must still exclude the first row and keep the other two.
        floating.setSafe(0, 1.0);
        scaled.setSafe(0, new BigDecimal("1.00"));
        for (FieldVector key : List.of(floating, scaled)) {
          key.setValueCount(1);
          var feature = new Float8Vector("x", allocator);
          feature.setSafe(0, 0.0); feature.setValueCount(1);
          try (Table supplied = new Table(List.of(key, feature));
              var reader = ArrowData.reader(query.materialize(schema, supplied).contextData(), allocator)) {
            assertTrue(reader.loadNextBatch());
            var kept = (org.apache.arrow.vector.UInt8Vector) reader.getVectorSchemaRoot().getVector("id");
            assertEquals(2, kept.getValueCount());
            assertEquals(2L, kept.get(0));
            assertEquals(Long.MIN_VALUE, kept.get(1));
          }
        }
      }
    }
  }

  @Test void roundedIdCannotScoreADifferentRow() {
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, 1, 2);
        var id = new Float8Vector("id", allocator); var x = new Float8Vector("x", allocator)) {
      id.allocateNew(2); x.allocateNew(2);
      id.setSafe(0, 3.); id.setSafe(1, (double) 9007199254740993L);
      x.setSafe(0, 1.5); x.setNull(1);
      id.setValueCount(2); x.setValueCount(2);
      try (Table score = new Table(List.of(id, x))) {
        var error = assertThrows(StructuredDataException.class,
            () -> new Request(context, score, "y", "regression"));
        assertTrue(error.getMessage().contains("id") && error.getMessage().contains("float64"), error.getMessage());
      }
    }
  }

  @Test void directRequestSurvivesCallerClosureAndRestoresRowOrder() throws Exception {
    Request request;
    try (RootAllocator allocator = new RootAllocator();
        Table context = table(allocator, true, 1, 2);
        Table predict = table(allocator, false, 3, 4)) {
      request = new Request(context, predict, "y", "regression");
      assertEquals(2, context.getRowCount());
      assertEquals(2, predict.getRowCount());
    }
    try (Endpoint endpoint = new Endpoint(); SdmClient client = SdmClient.connect(endpoint.url())) {
      assertEquals(2, request.contextRows()); assertEquals(2, request.predictRows());
      PredictionResult result = client.predict(request, SdmClient.KUMO_TABULAR);
      assertEquals(2, result.rows());
      try (ArrowReader reader = result.read(ArrowData.allocator())) {
        assertTrue(reader.loadNextBatch());
        assertEquals(0L, ((Number)reader.getVectorSchemaRoot().getVector("row_index").getObject(0)).longValue());
      }
      assertEquals(2, client.predict(request, SdmClient.KUMO_TABULAR).rows());
      endpoint.wrongId = true;
      assertThrows(StructuredDataException.class, () -> client.predict(request, SdmClient.KUMO_TABULAR));
    }
  }

  @Test void floatingHoldoutsUseTheTextSentToTheSession() throws Exception {
    try (var allocator = new RootAllocator()) {
      var floats = new Float8Vector("id", allocator);
      double[] ids = {1.0, -0.0, Math.nextUp(1.0), 1e-5, 2.0};
      for (int i = 0; i < ids.length; i++) floats.setSafe(i, ids[i]);
      floats.setValueCount(ids.length);
      checkTextHoldout(allocator, floats, List.of(1.0, -0.0, 1e-5),
          List.of("1.0", "-0.0", "1e-05", "A7"), List.of("1.0000000000000002", "2.0"));

      var decimals = new org.apache.arrow.vector.DecimalVector("id", allocator, 20, 2);
      decimals.setSafe(0, new BigDecimal("12345678901.50"));
      decimals.setSafe(1, new BigDecimal("12345678901.51"));
      decimals.setSafe(2, new BigDecimal("3.00"));
      decimals.setValueCount(3);
      checkTextHoldout(allocator, decimals, List.of(12345678901.5),
          List.of("12345678901.50", "A7"), List.of("12345678901.51", "3.00"));
    }
  }

  private static void checkTextHoldout(RootAllocator allocator, FieldVector id, List<Double> held,
      List<String> keys, List<String> expected) throws Exception {
    try (var endpoint = new Endpoint(); var client = SdmClient.connect(endpoint.url())) {
      var x = new Float8Vector("x", allocator);
      var y = new Float8Vector("y", allocator);
      var scoring = new VarCharVector("id", allocator);
      var feature = new Float8Vector("x", allocator);
      for (int i = 0; i < id.getValueCount(); i++) {
        x.setSafe(i, i); y.setSafe(i, 10 + i);
      }
      x.setValueCount(id.getValueCount()); y.setValueCount(id.getValueCount());
      for (int i = 0; i < keys.size(); i++) {
        scoring.setSafe(i, keys.get(i).getBytes(StandardCharsets.UTF_8)); feature.setSafe(i, i);
      }
      scoring.setValueCount(keys.size()); feature.setValueCount(keys.size());
      try (Table context = new Table(List.of(id, x, y)); Table score = new Table(List.of(scoring, feature))) {
        var schema = Schema.fromData(Map.of("data", context)).withPrimaryKey("data", "id")
            .withStype("data", "y", "numerical");
        var request = new Request(context, score, "y", "regression",
            RequestOptions.builder().schema(schema).entityTable("data").build());
        try (var fitted = client.fit(request, SdmClient.KUMO_TABULAR, held)) {
          var training = (Map<?, ?>) endpoint.calls.get(0).get("context");
          var rows = (List<?>) ((Map<?, ?>) training.get("instance_table")).get("rows");
          assertEquals(expected, rows.stream().map(row -> ((List<?>) row).get(0)).toList());
          assertEquals(keys.size(), fitted.predict(request).rows());
        }
        Request supplied = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id")
            .materialize(schema, score);
        try (var reader = ArrowData.reader(supplied.contextData(), allocator)) {
          assertTrue(reader.loadNextBatch());
          var kept = reader.getVectorSchemaRoot().getVector("id");
          assertEquals(expected.size(), kept.getValueCount());
          for (int i = 0; i < expected.size(); i++) {
            assertEquals(expected.get(i), kept.getObject(i).toString());
          }
        }
      }
    }
  }

  @Test void fitScoresWithoutResendingContextAndCleanupIsRetryable() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, 1, 2);
        Table predict = table(allocator, false, 3); Endpoint endpoint = new Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request = new Request(context, predict, "y", "regression");
      FittedModel fitted = client.fit(request, SdmClient.KUMO_TABULAR);
      assertEquals("s1", fitted.sessionId());
      assertEquals(1, fitted.predict(request).rows());
      assertFalse(endpoint.calls.get(1).containsKey("context"));
      endpoint.failDelete = true;
      assertThrows(StructuredDataException.class, fitted::close);
      assertFalse(fitted.isClosed());
      endpoint.failDelete = false; fitted.close(); fitted.close();
      assertTrue(fitted.isClosed()); assertEquals(2, endpoint.deletes);
      assertThrows(StructuredDataException.class, () -> fitted.predict(request));
    }
  }

  @Test void inferenceAdmissionIsSharedAcrossPredictionAndSessions() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, 1, 2, 3);
        Table scoring = table(allocator, false, 4); Endpoint endpoint = new Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request valid = new Request(context, scoring, "y", "regression",
          RequestOptions.builder().inference(Map.of("use_prediction_time", "no")).build());
      client.predict(valid, SdmClient.KUMO_TABULAR);
      assertEquals(false, ((Map<?, ?>) endpoint.calls.get(0).get("inference")).get("use_prediction_time"));
      try (FittedModel fitted = client.fit(valid, SdmClient.KUMO_TABULAR)) {
        for (Map<String, Object> options : List.of(
            java.util.Collections.<String, Object>singletonMap("use_prediction_time", null),
            Map.<String, Object>of("run_mode", 7),
            java.util.Collections.<String, Object>singletonMap("inference_config", null))) {
          Request invalid = new Request(context, scoring, "y", "regression",
              RequestOptions.builder().inference(options).build());
          int before = endpoint.calls.size();
          assertEquals("INVALID_REQUEST", assertThrows(StructuredDataException.class,
              () -> client.predict(invalid, SdmClient.KUMO_TABULAR)).code());
          assertEquals("INVALID_REQUEST", assertThrows(StructuredDataException.class,
              () -> client.fit(invalid, SdmClient.KUMO_TABULAR)).code());
          assertEquals("INVALID_REQUEST", assertThrows(StructuredDataException.class,
              () -> fitted.predict(invalid)).code());
          assertEquals(before, endpoint.calls.size());
        }
      }
    }
  }

  @Test void fittedHoldoutAndOverlapUseEntityKeys() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, 1, 2, 3);
        Table predict = table(allocator, false, 2); Endpoint endpoint = new Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request = new Request(context, predict, "y", "regression");
      try (FittedModel fitted = client.fit(request, SdmClient.KUMO_TABULAR, List.of(2L))) {
        assertEquals(1, fitted.predict(request).rows());
      }
      try (FittedModel fitted = client.fit(request, SdmClient.KUMO_TABULAR)) {
        assertEquals(1, fitted.predict(request).rows());
      }
    }
  }

  @Test void clientCloseAttemptsEverySessionWhenOneDeleteFails() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, 1, 2);
        Table scoring = table(allocator, false, 3); Endpoint endpoint = new Endpoint()) {
      SdmClient client = SdmClient.connect(endpoint.url());
      Request request = new Request(context, scoring, "y", "regression");
      FittedModel first = client.fit(request, SdmClient.KUMO_TABULAR);
      FittedModel second = client.fit(request, SdmClient.KUMO_TABULAR);
      endpoint.deleteFailuresRemaining = 1;
      assertThrows(StructuredDataException.class, client::close);
      assertEquals(2, endpoint.deletes);
      assertTrue(first.isClosed() ^ second.isClosed());
      assertThrows(StructuredDataException.class, () -> client.predict(request, SdmClient.KUMO_TABULAR));
      client.close();
      assertEquals(2, endpoint.deletes);
    }
  }

  @Test void pqlUsesOneTableAndDoesNotCallServerDuringMaterialize() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table all = table(allocator, true, 1, 2, 3, 4, 5, 6);
        Endpoint endpoint = new Endpoint(); SdmClient client = SdmClient.connect(endpoint.url())) {
      Schema schema = Schema.fromData(Map.of("data", all));
      Request request = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id").materialize(schema,
          MaterializeOptions.builder().indices(5L, 6L).numContextSamples(2).build());
      assertEquals(0, endpoint.calls.size());
      assertEquals(2, request.contextRows()); assertEquals(2, request.predictRows());
      assertEquals(2, client.predict(request, SdmClient.KUMO_TABULAR).rows());
      assertThrows(StructuredDataException.class, () -> PredictiveQuery.parse(
          "PREDICT data.y FOR EACH data.id").materialize(schema,
          MaterializeOptions.builder().indices(999L).build()));
    }
  }

  @Test void suppliedIntegerIdsMatchFloatingKeysOnlyWithoutPrecisionLoss() {
    try (RootAllocator allocator = new RootAllocator();
        Table exact = table(allocator, false, 1L << 60, 9);
        Table rounded = table(allocator, false, 1152921504606847000L)) {
      var id = new Float8Vector("id", allocator);
      var x = new Float8Vector("x", allocator);
      var y = new Float8Vector("y", allocator);
      for (int i = 0; i < 4; i++) {
        id.setSafe(i, i == 0 ? 0x1p60 : i);
        x.setSafe(i, i + 0.5);
        y.setSafe(i, i + 10.5);
      }
      id.setValueCount(4); x.setValueCount(4); y.setValueCount(4);
      try (Table all = new Table(List.of(id, x, y))) {
        Schema schema = Schema.fromData(Map.of("data", all)).withPrimaryKey("data", "id");
        var query = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id");
        assertEquals(3, query.materialize(schema, exact).contextRows());
        assertThrows(StructuredDataException.class, () -> query.materialize(schema, rounded));
      }
    }
  }

  @Test void suppliedRowsHoldOutEveryKnownIdEvenAlongsideNewIds() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table all = table(allocator, true, 1, 2, 3, 4);
        Table scoring = table(allocator, false, 2, 9, 2)) {
      Request request = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id")
          .materialize(Schema.fromData(Map.of("data", all)), scoring);
      try (ArrowReader reader = ArrowData.reader(request.predictData(), allocator)) {
        assertTrue(reader.loadNextBatch());
        BigIntVector ids = (BigIntVector) reader.getVectorSchemaRoot().getVector("id");
        assertEquals(3, ids.getValueCount());
        assertArrayEquals(new long[] {2, 9, 2}, new long[] {ids.get(0), ids.get(1), ids.get(2)});
        assertNull(reader.getVectorSchemaRoot().getVector("y"));
      }
      try (ArrowReader reader = ArrowData.reader(request.contextData(), allocator)) {
        assertTrue(reader.loadNextBatch());
        BigIntVector ids = (BigIntVector) reader.getVectorSchemaRoot().getVector("id");
        assertEquals(3, ids.getValueCount());
        assertArrayEquals(new long[] {1, 3, 4}, new long[] {ids.get(0), ids.get(1), ids.get(2)});
      }
    }
  }

  @Test void timestampIndicesMatchNativeRowsBeforeSessionEncoding() throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      var id = new org.apache.arrow.vector.TimeStampNanoVector("at", allocator);
      var x = new Float8Vector("x", allocator);
      var y = new Float8Vector("y", allocator);
      long[] times = {-1, 0, 1, 1000, 2000, 3000};
      id.allocateNew(times.length); x.allocateNew(times.length); y.allocateNew(times.length);
      for (int i = 0; i < times.length; i++) {
        id.setSafe(i, times[i]); x.setSafe(i, i); y.setSafe(i, i + 0.5);
      }
      id.setValueCount(times.length); x.setValueCount(times.length); y.setValueCount(times.length);
      try (Table all = new Table(List.of(id, x, y))) {
        Schema schema = Schema.fromData(Map.of("data", all)).withPrimaryKey("data", "at");
        Instant zero = Instant.EPOCH;
        Request request = PredictiveQuery.parse("PREDICT data.y FOR EACH data.at").materialize(schema,
            MaterializeOptions.builder().indices(zero.plusNanos(1), zero)
                .contextIndices(zero.minusNanos(1), zero, zero.plusNanos(1000), zero.plusNanos(2000)).build());
        assertEquals(3, request.contextRows());
        try (ArrowReader reader = ArrowData.reader(request.predictData(), allocator)) {
          assertTrue(reader.loadNextBatch());
          var ids = (org.apache.arrow.vector.TimeStampNanoVector) reader.getVectorSchemaRoot().getVector("at");
          assertEquals(2, ids.getValueCount());
          assertEquals(1, ids.get(0));
          assertEquals(0, ids.get(1));
        }
      }
    }
  }

  @Test void suppliedPqlScoringAndClientSessionCleanup() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table all = table(allocator, true, 1, 2, 3);
        Table scoring = table(allocator, false, 8, 9); Endpoint endpoint = new Endpoint()) {
      Schema schema = Schema.fromData(Map.of("data", all));
      Request request = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id").materialize(schema, scoring);
      assertEquals(3, request.contextRows());
      assertEquals(2, request.predictRows());
      SdmClient client = SdmClient.connect(endpoint.url());
      FittedModel fitted = client.fit(request, SdmClient.KUMO_TABULAR);
      assertEquals(2, fitted.predict(request).rows());
      Request different = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id ").materialize(schema, scoring);
      assertThrows(StructuredDataException.class, () -> fitted.predict(different));
      client.close();
      assertTrue(fitted.isClosed());
      assertEquals(1, endpoint.deletes);
      client.close();
      assertEquals(1, endpoint.deletes);
    }
  }

  @Test void pqlRetainsLogicalTimestampAndExactDecimalKeys() throws Exception {
    for (boolean large : new boolean[] {true, false}) {
    try (RootAllocator allocator = new RootAllocator()) {
      var id = new org.apache.arrow.vector.DecimalVector("id", allocator, 38, large ? 2 : 26);
      var amount = new org.apache.arrow.vector.DecimalVector("amount", allocator, 30, 2);
      var time = new org.apache.arrow.vector.TimeStampMicroVector("when", allocator);
      var target = new Float8Vector("y", allocator);
      id.allocateNew(3); amount.allocateNew(3); time.allocateNew(3); target.allocateNew(3);
      // A float's exact value and its shortest double spelling are distinct IDs.
      var exact = new BigDecimal("0.20000000298023223876953125");
      var ids = List.of(BigDecimal.valueOf((double) 0.2f), exact, BigDecimal.ONE);
      for (int i = 0; i < 3; i++) {
        id.setSafe(i, large
            ? new BigDecimal("9007199254740993.25").add(BigDecimal.valueOf(i))
            : ids.get(i).setScale(26));
        amount.setSafe(i, new BigDecimal("3.25"));
        time.setSafe(i, 1_700_000_000_123456L + i); target.setSafe(i, i * 10.5);
      }
      id.setValueCount(3); amount.setValueCount(3); time.setValueCount(3); target.setValueCount(3);
      try (Table all = new Table(List.of(id, amount, time, target)); Endpoint endpoint = new Endpoint();
          SdmClient client = SdmClient.connect(endpoint.url())) {
        if (large) {
          StructuredDataException precision = assertThrows(StructuredDataException.class,
              () -> PredictiveQuery.parse("PREDICT data.y FOR EACH data.id")
                  .materialize(Schema.fromData(Map.of("data", all)), MaterializeOptions.builder()
                      .indices(new BigDecimal("9007199254740994.25")).build()));
          assertTrue(precision.getMessage().contains("without losing precision"));
          continue;
        }
        var query = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id");
        var schema = Schema.fromData(Map.of("data", all));
        Request request = query.materialize(schema, MaterializeOptions.builder()
            .indices((double) 0.2f).build());
        assertEquals(1, request.predictRows());
        assertEquals(1, query.materialize(schema, MaterializeOptions.builder()
            .indices(exact).build()).predictRows());
        // A supplied double, unlike an explicit index, cannot disambiguate
        // the two decimals. Neither answer should reach the model.
        var scoreId = new Float8Vector("id", allocator);
        scoreId.setSafe(0, (double) 0.2f);
        scoreId.setValueCount(1);
        var scoreAmount = new org.apache.arrow.vector.DecimalVector("amount", allocator, 30, 2);
        scoreAmount.setSafe(0, new BigDecimal("3.25"));
        scoreAmount.setValueCount(1);
        var scoreTime = new org.apache.arrow.vector.TimeStampMicroVector("when", allocator);
        scoreTime.setSafe(0, 1_700_000_000_123457L);
        scoreTime.setValueCount(1);
        try (Table supplied = new Table(List.of(scoreId, scoreAmount, scoreTime));
            ArrowReader reader = ArrowData.reader(query.materialize(schema, supplied).contextData(), allocator)) {
          assertTrue(reader.loadNextBatch());
          var rows = reader.getVectorSchemaRoot();
          assertEquals(1, rows.getRowCount());
          assertEquals(BigDecimal.ONE.setScale(26), rows.getVector("id").getObject(0));
        }
        assertEquals(1, client.predict(request, SdmClient.KUMO_TABULAR).rows());
        assertTrue(new String(Json.write(endpoint.calls.get(0)), StandardCharsets.UTF_8).contains("3.25"));
        try (ArrowReader reader = ArrowData.reader(request.predictData(), allocator)) {
          assertTrue(reader.loadNextBatch());
          assertTrue(reader.getVectorSchemaRoot().getSchema().findField("when").getType()
              instanceof ArrowType.Timestamp);
          assertEquals(1_700_000_000_123457L,
              ((org.apache.arrow.vector.TimeStampMicroVector) reader.getVectorSchemaRoot().getVector("when")).get(0));
        }
      }
    }
  }
    }

  @Test void pqlBigIntegerKeysDoNotRoundThroughDouble() {
    try (RootAllocator allocator = new RootAllocator();
        Table all = table(allocator, true, 9_007_199_254_740_993L, 9_007_199_254_740_994L)) {
      Request request = PredictiveQuery.parse("PREDICT data.y FOR EACH data.id")
          .materialize(Schema.fromData(Map.of("data", all)), MaterializeOptions.builder()
              .indices(new java.math.BigInteger("9007199254740993")).build());
      assertEquals(1, request.predictRows());
    }
  }

  @Test void snapshotRetainsNullAndValidNanSeparately() throws Exception {
    try (RootAllocator allocator = new RootAllocator()) {
      var id = new BigIntVector("id", allocator);
      var feature = new Float8Vector("x", allocator);
      var target = new Float8Vector("y", allocator);
      id.allocateNew(2); feature.allocateNew(2); target.allocateNew(2);
      id.setSafe(0, 1); id.setSafe(1, 2);
      feature.setNull(0); feature.setSafe(1, Double.NaN);
      target.setSafe(0, 1.5); target.setSafe(1, 3.5);
      id.setValueCount(2); feature.setValueCount(2); target.setValueCount(2);
      try (Table context = new Table(List.of(id, feature, target));
          Table scoring = table(allocator, false, 3); Endpoint endpoint = new Endpoint();
          SdmClient client = SdmClient.connect(endpoint.url())) {
        Request request = new Request(context, scoring, "y", "regression");
        try (ArrowReader reader = ArrowData.reader(request.contextData(), allocator)) {
          assertTrue(reader.loadNextBatch());
          var values = (Float8Vector) reader.getVectorSchemaRoot().getVector("x");
          assertTrue(values.isNull(0));
          assertFalse(values.isNull(1));
          assertTrue(Double.isNaN(values.get(1)));
        }
        assertEquals(1, client.predict(request, SdmClient.KUMO_TABULAR).rows());
      }
    }
  }

  @Test
  @org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable(named = "SDM_TABULAR_LIVE_URL", matches = ".+")
  void liveTabularDirectAndRepeatedSession() throws Exception {
    long[] ids = java.util.stream.LongStream.rangeClosed(1, 40).toArray();
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, ids);
        Table scoring = table(allocator, false, 41, 42);
        SdmClient client = SdmClient.connect(System.getenv("SDM_TABULAR_LIVE_URL"))) {
      Request request = new Request(context, scoring, "y", "regression");
      Map<String, Object> evidence = new java.util.LinkedHashMap<>();
      evidence.put("direct", liveRows(client.predict(request, SdmClient.KUMO_TABULAR), allocator));
      try (FittedModel fitted = client.fit(request, SdmClient.KUMO_TABULAR)) {
        evidence.put("first", liveRows(fitted.predict(request), allocator));
        evidence.put("second", liveRows(fitted.predict(request), allocator));
      }
      String destination = System.getenv("SDM_TABULAR_LIVE_EVIDENCE");
      if (destination != null) java.nio.file.Files.write(java.nio.file.Path.of(destination), Json.write(evidence));
    }
  }

  private static List<Object> liveRows(PredictionResult result, RootAllocator allocator) throws Exception {
    assertEquals(2, result.rows());
    List<Object> rows = new ArrayList<>();
    try (ArrowReader reader = result.read(allocator)) {
      while (reader.loadNextBatch()) {
        var root = reader.getVectorSchemaRoot();
        for (int row = 0; row < root.getRowCount(); row++) {
          Map<String, Object> values = new java.util.LinkedHashMap<>();
          for (FieldVector vector : root.getFieldVectors()) {
            Object value = vector.getObject(row);
            values.put(vector.getName(), value instanceof Number || value instanceof Boolean || value == null
                ? value : value.toString());
          }
          rows.add(values);
        }
      }
    }
    return rows;
  }

  @Test void snapshotPreparationMeasurement() {
    long[] ids = java.util.stream.LongStream.range(0, 10_000).toArray();
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, ids);
        Table scoring = table(allocator, false, 10_001)) {
      long before = System.nanoTime();
      Request request = new Request(context, scoring, "y", "regression");
      long nanos = System.nanoTime() - before;
      assertEquals(10_000, request.contextRows());
      assertEquals(10_000, context.getRowCount());
      System.out.println("Tabular 10k x 3 preparation: ms=" + nanos / 1_000_000.0
          + ", retained IPC bytes=" + (request.contextData().length + request.predictData().length)
          + ", caller Arrow allocated bytes=" + allocator.getAllocatedMemory());
    }
  }

  @Test void emptyScoringDoesNotContactModelAndInvalidTasksFailAtConstruction() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); Table context = table(allocator, true, 1, 2);
        Table empty = table(allocator, false); Endpoint endpoint = new Endpoint();
        SdmClient client = SdmClient.connect(endpoint.url())) {
      Request request = new Request(context, empty, "y", "regression");
      assertEquals(0, client.predict(request, SdmClient.KUMO_TABULAR).rows());
      assertEquals(0, endpoint.calls.size());
      assertThrows(StructuredDataException.class, () -> new Request(context, empty, "y", "bogus"));
      assertThrows(StructuredDataException.class, () -> new Request(context, context, "y", "regression"));
    }
  }

  @Test void dictionaryInputPreservesValuesAndCallerOwnership() throws Exception {
    try (RootAllocator allocator = new RootAllocator(); VarCharVector words = new VarCharVector("dictionary", allocator)) {
      words.allocateNew(); words.setSafe(0, "red".getBytes(StandardCharsets.UTF_8));
      words.setSafe(1, "blue".getBytes(StandardCharsets.UTF_8)); words.setValueCount(2);
      DictionaryEncoding encoding = new DictionaryEncoding(7L, false, new ArrowType.Int(32, true));
      Dictionary dictionary = new Dictionary(words, encoding);
      DictionaryProvider.MapDictionaryProvider provider = new DictionaryProvider.MapDictionaryProvider(dictionary);
      Field field = new Field("color", new FieldType(true, new ArrowType.Int(32, true), encoding), null);
      IntVector contextColor = (IntVector)field.createVector(allocator);
      contextColor.allocateNew(2); contextColor.setSafe(0, 0); contextColor.setSafe(1, 1); contextColor.setValueCount(2);
      Float8Vector y = new Float8Vector("y", allocator); y.allocateNew(2); y.setSafe(0, 2); y.setSafe(1, 3); y.setValueCount(2);
      IntVector predictColor = (IntVector)field.createVector(allocator);
      predictColor.allocateNew(1); predictColor.setSafe(0, 1); predictColor.setValueCount(1);
      try (Table context = new Table(List.of(contextColor, y), 2, provider);
          Table predict = new Table(List.of(predictColor), 1, provider);
          Endpoint endpoint = new Endpoint(); SdmClient client = SdmClient.connect(endpoint.url())) {
        try (var reader = com.nvidia.sdm.internal.ArrowData.reader(com.nvidia.sdm.internal.ArrowTabular.snapshot(context), allocator)) {
          assertTrue(reader.loadNextBatch());
        }
        Request request = new Request(context, predict, "y", "regression");
        assertEquals(2, context.getRowCount());
        assertEquals(1, client.predict(request, SdmClient.KUMO_TABULAR).rows());
        assertTrue(Json.write(endpoint.calls.get(0)).length > 0);
        assertTrue(new String(Json.write(endpoint.calls.get(0)), StandardCharsets.UTF_8).contains("blue"));
      }
    }
  }
}
